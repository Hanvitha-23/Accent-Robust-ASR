"""
Model I/O module for Qwen2-Audio Base transcription tasks.
"""

import torch
import librosa
import logging
from pathlib import Path
from typing import Dict, Optional, Any, Tuple
import numpy as np

logger = logging.getLogger(__name__)


class Qwen2AudioIO:
    """
    Qwen2Audio I/O processor for Base model transcription.
    """
    
    def __init__(self, config: dict, model, processor, tokenizer, audio_cache=None):
        self.config = config
        self.model = model
        self.processor = processor
        self.tokenizer = tokenizer
        self.logger = logger
        self.audio_cache = audio_cache
        
        self.device = config['experiment']['device']
        
        # Use processor's official sample rate
        self.sample_rate = processor.feature_extractor.sampling_rate
        config_sr = config['dataset']['audio'].get('sample_rate')
        if config_sr and config_sr != self.sample_rate:
            logger.warning(f"Config sample rate ({config_sr}) differs from processor ({self.sample_rate}), using processor's")
        
        # Prompt strategy
        self.prompt_mode = config.get('prompt', {}).get('mode', 'optimal')
        self.user_template = config.get('prompt', {}).get('user_template', 
                                                          'Identify the words spoken by the speaker and transcribe:')
        
        logger.info("Initialized Qwen2Audio I/O processor")
        logger.info(f"Sample rate: {self.sample_rate} Hz (from processor)")
        logger.info(f"Prompt mode: {self.prompt_mode}")
        logger.info(f"Prompt template: {self.user_template}")
        if audio_cache is not None and audio_cache.enabled:
            logger.info("Audio feature cache enabled")
    
    def load_audio(self, audio_path: str) -> np.ndarray:
        """Load an audio file and resample to the target rate."""
        audio_path = Path(audio_path)
        audio, sr = librosa.load(str(audio_path), sr=self.sample_rate)
        
        logger.debug(f"Loaded audio: {audio_path.name}, duration: {len(audio)/sr:.2f}s")
        
        return audio
    
    def _get_prompt_text(self, prompt_mode: str = None) -> str:
        """Get prompt text based on mode."""
        mode = prompt_mode or self.prompt_mode
        
        if mode == 'optimal':
            return f"<|audio_bos|><|AUDIO|><|audio_eos|>{self.user_template}"
        
        elif mode == 'simple':
            return "<|audio_bos|><|AUDIO|><|audio_eos|>Transcribe the audio:"
        
        elif mode == 'minimal':
            return "<|audio_bos|><|AUDIO|><|audio_eos|>\n"
        
        elif mode == 'audio_only':
            return "<|audio_bos|><|AUDIO|><|audio_eos|>"
        
        else:
            return f"<|audio_bos|><|AUDIO|><|audio_eos|>{self.user_template}"
    
    def prepare_inputs(
        self,
        audio_path: str,
        transcription: Optional[str] = None,
        include_labels: bool = True,
        prompt_mode: str = None
    ) -> Dict[str, torch.Tensor]:
        """Prepare model inputs, optionally with teacher-forcing labels."""
        try:
            # Prefer cached processor outputs (verify prompt consistency)
            text = self._get_prompt_text(prompt_mode)
            
            cached_outputs = None
            if self.audio_cache is not None:
                cached_outputs = self.audio_cache.load_processor_outputs(
                    audio_path, self.device, prompt_mode=self.prompt_mode
                )
                
                if cached_outputs is not None:
                    temp_prompt_encoding = self.tokenizer(text, return_tensors="pt", add_special_tokens=False)
                    expected_prompt_length = temp_prompt_encoding['input_ids'].shape[1]
                    
                    if cached_outputs['input_ids'].shape[1] < expected_prompt_length:
                        logger.debug(f"Cache invalidated (prompt updated): {audio_path}")
                        cached_outputs = None
            
            if cached_outputs is not None:
                inputs = cached_outputs
                logger.debug(f"Using cache: {audio_path}")
            else:
                audio = self.load_audio(audio_path)
                
                logger.debug(f"Prompt text: '{text}'")
                
                inputs = self.processor(
                    text=text,
                    audio=audio,
                    return_tensors="pt",
                    sampling_rate=self.sample_rate
                )
                
                # Cache outputs
                if self.audio_cache is not None:
                    cache_outputs = {k: v for k, v in inputs.items() if isinstance(v, torch.Tensor)}
                    self.audio_cache.save_processor_outputs(
                        audio_path, cache_outputs, prompt_mode=self.prompt_mode
                    )
            
            # Move to device
            inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                     for k, v in inputs.items()}
            
            if include_labels and transcription:
                # Tokenize transcription
                target_text = transcription
                target_encoding = self.tokenizer(
                    target_text,
                    return_tensors="pt",
                    add_special_tokens=False
                )
                
                target_ids = target_encoding['input_ids'].to(self.device)
                
                # Save original prompt length for logits extraction later
                prompt_length = inputs['input_ids'].shape[1]
                
                # Teacher forcing: concat target to input_ids
                extended_input_ids = torch.cat([
                    inputs['input_ids'],
                    target_ids
                ], dim=1)
                
                # Extend attention_mask if present
                if 'attention_mask' in inputs:
                    extended_attention_mask = torch.cat([
                        inputs['attention_mask'],
                        torch.ones((1, target_ids.shape[1]), dtype=inputs['attention_mask'].dtype, device=self.device)
                    ], dim=1)
                    inputs['attention_mask'] = extended_attention_mask
                
                # Create labels (prompt part masked with -100, target part has real tokens)
                labels = torch.full(
                    (1, extended_input_ids.shape[1]),
                    -100,
                    dtype=torch.long,
                    device=self.device
                )
                labels[0, prompt_length:] = target_ids[0]
                
                # Update inputs
                inputs['input_ids'] = extended_input_ids
                inputs['labels'] = labels
                inputs['target_ids'] = target_ids
                inputs['prompt_length'] = prompt_length
            
            return inputs
        
        except Exception as e:
            logger.error(f"prepare_inputs failed: {e}")
            raise
    
    def generate_transcription(
        self,
        audio_path: str,
        max_new_tokens: int = 100,
        prompt_mode: str = None,
        **generation_kwargs
    ) -> str:
        """Generate transcription from audio."""
        inputs = self.prepare_inputs(audio_path, include_labels=False, prompt_mode=prompt_mode)
        
        # Remove meta keys
        inputs.pop('target_ids', None)
        inputs.pop('prompt_length', None)
        
        # Log input info (debug)
        logger.debug(f"Generate inputs: {list(inputs.keys())}")
        logger.debug(f"input_ids shape: {inputs['input_ids'].shape}")
        if 'audio_values' in inputs:
            logger.debug(f"audio_values shape: {inputs.get('audio_values').shape}")
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                **generation_kwargs
            )
        
        # Trim input portion, decode only generated transcription
        input_length = inputs['input_ids'].shape[1]
        generated_ids = outputs[0, input_length:]
        
        # Decode generated part (excluding input prompt)
        transcription = self.tokenizer.decode(
            generated_ids, 
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        ).strip()
        
        # Clean up dash prefixes the model sometimes outputs
        if transcription.startswith('- '):
            transcription = transcription[2:].strip()
        elif transcription.startswith('-'):
            transcription = transcription[1:].strip()
        
        logger.debug(f"Input length: {input_length}")
        logger.debug(f"Generated length: {len(generated_ids)}")
        logger.debug(f"Transcription: '{transcription}'")
        
        return transcription
    
    def forward(
        self,
        audio_path: str,
        transcription: str,
        return_loss: bool = True,
        return_logits: bool = False
    ) -> Dict[str, Any]:
        """Forward pass with optional loss/logits return."""
        inputs = self.prepare_inputs(audio_path, transcription, include_labels=True)
        
        # Forward pass
        with torch.no_grad():
            outputs = self.model(**inputs, use_cache=False)
        
        result = {}
        
        if return_loss:
            result['loss'] = outputs.loss
        
        if return_logits:
            result['logits'] = outputs.logits
        
        return result
    
    def compute_logits_for_text(
        self,
        audio_path: str,
        target_text: str
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute logits for the target text portion."""
        inputs = self.prepare_inputs(audio_path, target_text, include_labels=True)
        
        target_ids = inputs.pop('target_ids')
        prompt_length = inputs.pop('prompt_length')
        
        with torch.no_grad():
            outputs = self.model(**inputs, use_cache=False)
        
        # Extract logits for the transcription portion
        logits = outputs.logits  # (batch, seq_len, vocab_size)
        transcription_logits = logits[:, prompt_length-1:prompt_length-1+target_ids.shape[1], :]
        
        return transcription_logits, target_ids
    
    def get_model_structure_info(self) -> Dict[str, Any]:
        """Get model structure information."""
        info = {
            'model_type': type(self.model).__name__,
            'modules': []
        }
        
        for name, module in self.model.named_children():
            module_info = {
                'name': name,
                'type': type(module).__name__,
                'submodules': []
            }
            
            if hasattr(module, 'layers'):
                module_info['num_layers'] = len(module.layers)
                module_info['layer_type'] = type(module.layers[0]).__name__ if module.layers else None
            
            info['modules'].append(module_info)
        
        return info

