#!/usr/bin/env python3
"""Paired word, phone, and articulatory analysis for L2-ARCTIC.

PER is text-derived: canonical TextGrid phones versus CMUdict phones of each
ASR hypothesis. It is not a direct acoustic phone-recognition score. Human
perceived-phone annotations are analyzed separately where available.
"""
from __future__ import annotations
import argparse, csv, json, re, string
from collections import Counter
from pathlib import Path
import cmudict, jiwer, numpy as np

ACCENTS=("arabic","hindi","spanish"); SYSTEMS=("baseline","steering","lora")
SIL={"","SIL","SP","SPN","PAU"}
ALIASES={"AX":"AH","AXR":"ER","IX":"IH","UX":"UW","EL":"L","EM":"M","EN":"N","NX":"N","DX":"D"}
PLACE={**{p:"bilabial" for p in("P","B","M")},**{p:"labiodental" for p in("F","V")},**{p:"dental" for p in("TH","DH")},**{p:"alveolar" for p in("T","D","S","Z","N","L")},**{p:"postalveolar" for p in("SH","ZH","CH","JH","R")},"Y":"palatal","W":"labio-velar",**{p:"velar" for p in("K","G","NG")},"HH":"glottal"}
MANNER={**{p:"stop" for p in("P","B","T","D","K","G")},**{p:"affricate" for p in("CH","JH")},**{p:"fricative" for p in("F","V","TH","DH","S","Z","SH","ZH","HH")},**{p:"nasal" for p in("M","N","NG")},**{p:"approximant" for p in("L","R","W","Y")}}
VOICELESS={"P","T","K","F","TH","S","SH","CH","HH"}
VOWELS={"IY","IH","EY","EH","AE","AH","ER","UW","UH","OW","AO","AA","AY","AW","OY"}
HEIGHT={**{p:"high" for p in("IY","IH","UW","UH")},**{p:"mid" for p in("EY","EH","AH","ER","OW","AO")},**{p:"low" for p in("AE","AA")},**{p:"diphthong" for p in("AY","AW","OY")}}
BACKNESS={**{p:"front" for p in("IY","IH","EY","EH","AE")},**{p:"central" for p in("AH","ER")},**{p:"back" for p in("UW","UH","OW","AO","AA")},**{p:"diphthong" for p in("AY","AW","OY")}}
ROUNDING={**{p:"rounded" for p in("UW","UH","OW","AO","OY")},**{p:"unrounded" for p in("IY","IH","EY","EH","AE","AH","ER","AA","AY")},"AW":"mixed"}

def norm_text(x): return " ".join(x.lower().translate(str.maketrans("","",string.punctuation)).split())
def norm_phone(x):
    x=re.sub(r"[0-9]","",x.strip().upper().replace("*","")); return ALIASES.get(x,x)

def intervals(path):
    text=path.read_text(errors="replace"); start=text.find('name = "phones"')
    if start<0: raise ValueError(f"phones tier missing: {path}")
    block=text[start:]; nxt=re.search(r"\n\s*item \[\d+\]:",block[1:])
    if nxt: block=block[:nxt.start()+1]
    pat=re.compile(r'intervals \[\d+\]:\s*\n\s*xmin = ([0-9.eE+-]+)\s*\n\s*xmax = ([0-9.eE+-]+)\s*\n\s*text = "(.*?)"',re.S)
    out=[(float(m.group(1)),float(m.group(2)),m.group(3)) for m in pat.finditer(block)]
    if not out: raise ValueError(f"no intervals: {path}")
    return out

def canonical(path): return [p for p in (norm_phone(x[2].split(",",1)[0]) for x in intervals(path)) if p not in SIL]
def manual(path):
    seq=[]; events=[]
    for lo,hi,raw in intervals(path):
        q=[z.strip() for z in raw.split(",")]
        if len(q)>=3 and q[-1].lower() in{"s","a","d"}:
            can,per=norm_phone(q[0]),norm_phone(q[1]); kind={"s":"substitution","a":"addition","d":"deletion"}[q[-1].lower()]
        else: can=per=norm_phone(raw); kind="correct"
        if can in SIL and kind!="addition": continue
        events.append({"xmin":lo,"xmax":hi,"raw":raw,"canonical":can,"perceived":per,"event_type":kind})
        if kind!="addition" and can not in SIL: seq.append(can)
    return seq,events

def text_phones(text,dictionary):
    words=re.findall(r"[a-z]+(?:'[a-z]+)?",text.lower().replace("’","'")); out=[]; oov=[]
    for word in words:
        prons=dictionary.get(word)
        if not prons and word.endswith("'s") and word[:-2] in dictionary: prons=[dictionary[word[:-2]][0]+["Z"]]
        if prons: out += [norm_phone(p) for p in prons[0]]
        else: oov.append(word); out.append("<UNK>")
    return out,oov,len(words)

def align(ref,hyp):
    n,m=len(ref),len(hyp); d=np.zeros((n+1,m+1),dtype=np.int32); d[:,0]=np.arange(n+1); d[0,:]=np.arange(m+1)
    for i in range(1,n+1):
        for j in range(1,m+1): d[i,j]=min(d[i-1,j-1]+(ref[i-1]!=hyp[j-1]),d[i-1,j]+1,d[i,j-1]+1)
    out=[]; i=n; j=m
    while i or j:
        if i and j and ref[i-1]==hyp[j-1] and d[i,j]==d[i-1,j-1]: out.append((ref[i-1],hyp[j-1],"correct")); i-=1; j-=1
        elif i and j and d[i,j]==d[i-1,j-1]+1: out.append((ref[i-1],hyp[j-1],"substitution")); i-=1; j-=1
        elif i and d[i,j]==d[i-1,j]+1: out.append((ref[i-1],"<DEL>","deletion")); i-=1
        else: out.append(("<INS>",hyp[j-1],"insertion")); j-=1
    return out[::-1]

def dimensions(p):
    if p in PLACE: return [("phone_type","consonant"),("consonant_place",PLACE[p]),("consonant_manner",MANNER[p]),("consonant_voicing","voiceless" if p in VOICELESS else "voiced")]
    if p in VOWELS: return [("phone_type","vowel"),("vowel_height",HEIGHT[p]),("vowel_backness",BACKNESS[p]),("vowel_rounding",ROUNDING[p])]
    return [("phone_type","other")]

def word_errors(ref,hyp):
    x=jiwer.process_words(norm_text(ref),norm_text(hyp)); return x.substitutions+x.deletions+x.insertions

def char_errors(ref,hyp):
    x=jiwer.process_characters(norm_text(ref).replace(" ",""),norm_text(hyp).replace(" ","")); return x.substitutions+x.deletions+x.insertions

def write_csv(path,rows):
    rows=list(rows)
    if not rows: return
    with path.open("w",newline="") as f: w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def load_predictions(repo,splits):
    pred={s:{} for s in SYSTEMS}
    for line in (repo/"experiment_outcome/baseline_l2arctic/full/predictions.jsonl").open(): x=json.loads(line); pred["baseline"][x["audio_path"]]=x["hypothesis"]
    for path in (repo/"experiment_outcome/global_steering_l2arctic/full_test_l18_a5/predictions").rglob("layer_18_alpha_5.jsonl"):
        for line in path.open(): x=json.loads(line); pred["steering"][x["audio_path"]]=x["steered_hypothesis"]
    root=repo/"experiment_outcome/finetune/l2arctic_all_layers_2080ti"
    for accent in ACCENTS:
        for fold in range(1,5):
            key=f"{accent}/leave_both_fold{fold}"; path=root/f"{accent}_fold{fold}/eval_full"/f"eval_{accent}__leave_both_fold{fold}_finetuned.json"
            results=json.loads(path.read_text())["per_sample"]; samples=splits[key]["test"]; assert len(results)==len(samples)
            for sample,result in zip(samples,results):
                assert norm_text(sample["text"])==norm_text(result["reference"]); pred["lora"][sample["audio"]]=result["prediction"]
    return pred

def summarize(rows,scope,system):
    rw=sum(x["ref_words"] for x in rows); rc=sum(x["ref_chars"] for x in rows); rp=sum(x["ref_phones"] for x in rows)
    we=sum(x[f"{system}_word_errors"] for x in rows); ce=sum(x[f"{system}_char_errors"] for x in rows); pe=sum(x[f"{system}_phone_errors"] for x in rows)
    return {"scope":scope,"system":system,"utterances":len(rows),"word_errors":we,"ref_words":rw,"corpus_wer":100*we/rw,"macro_wer":100*np.mean([x[f"{system}_word_errors"]/x["ref_words"] for x in rows]),"char_errors":ce,"ref_chars":rc,"cer_no_spaces":100*ce/rc,"phone_errors":pe,"ref_phones":rp,"per":100*pe/rp,"exact_matches":sum(x[f"{system}_exact"] for x in rows),"oov_words":sum(x[f"{system}_oov_words"] for x in rows),"hypothesis_words":sum(x[f"{system}_hyp_words"] for x in rows)}
def boot(rows,metric,candidate,reps,seed):
    rng=np.random.default_rng(seed); n=len(rows); vals=np.empty(reps); dk="ref_words" if metric=="word" else "ref_phones"
    for b in range(reps):
        ids=rng.integers(0,n,n); den=sum(rows[i][dk] for i in ids); vals[b]=100*(sum(rows[i][f"{candidate}_{metric}_errors"] for i in ids)-sum(rows[i][f"baseline_{metric}_errors"] for i in ids))/den
    return np.quantile(vals,[.025,.975]).tolist()

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--repo",type=Path,default=Path(__file__).resolve().parents[1]); ap.add_argument("--output",type=Path); ap.add_argument("--bootstrap",type=int,default=5000); ap.add_argument("--seed",type=int,default=1234); args=ap.parse_args()
    repo=args.repo.resolve(); output=(args.output or repo/"experiment_outcome/extended_analysis_l2arctic").resolve(); output.mkdir(parents=True,exist_ok=True)
    splits=json.loads((repo/"finetune/data/l2arctic_strict_aligned_splits.json").read_text())["accents"]; predictions=load_predictions(repo,splits); dictionary=cmudict.dict()
    rows=[]; confusions=Counter(); pstats=Counter(); cats=Counter(); mraw=Counter(); masr=Counter(); mcoverage=Counter()
    with (output/"per_utterance.jsonl").open("w") as out:
        for accent in ACCENTS:
            for fold in range(1,5):
                for sample in splits[f"{accent}/leave_both_fold{fold}"]["test"]:
                    audio=Path(sample["audio"]); refp=canonical(audio.parents[1]/"textgrid"/f"{audio.stem}.TextGrid")
                    row={"accent":accent,"fold":f"leave_both_fold{fold}","speaker_id":sample["speaker_id"],"sentence_id":sample["sentence_id"],"audio_path":str(audio),"reference":sample["text"],"ref_words":len(norm_text(sample["text"]).split()),"ref_chars":len(norm_text(sample["text"]).replace(" ","")),"ref_phones":len(refp)}
                    for system in SYSTEMS:
                        hyp=predictions[system][str(audio)]; hypp,oov,hwords=text_phones(hyp,dictionary); al=align(refp,hypp); ops=Counter(x[2] for x in al)
                        row.update({f"{system}_hypothesis":hyp,f"{system}_word_errors":word_errors(sample["text"],hyp),f"{system}_char_errors":char_errors(sample["text"],hyp),f"{system}_phone_errors":ops["substitution"]+ops["deletion"]+ops["insertion"],f"{system}_phone_substitutions":ops["substitution"],f"{system}_phone_deletions":ops["deletion"],f"{system}_phone_insertions":ops["insertion"],f"{system}_exact":norm_text(sample["text"])==norm_text(hyp),f"{system}_oov_words":len(oov),f"{system}_oov_types":sorted(set(oov)),f"{system}_hyp_words":hwords})
                        for rp,hp,op in al:
                            confusions[(accent,system,rp,hp,op)]+=1
                            if rp!="<INS>":
                                pstats[(accent,system,rp,op)]+=1
                                for dim,cat in dimensions(rp): cats[(accent,system,dim,cat,op)]+=1
                    ann=audio.parents[1]/"annotation"/f"{audio.stem}.TextGrid"
                    if ann.exists():
                        mcoverage[accent]+=1; mref,events=manual(ann); ref_events=[e for e in events if e["event_type"]!="addition" and e["canonical"] not in SIL]
                        assert len(mref)==len(ref_events)
                        for e in events:
                            if e["event_type"]!="correct": mraw[(accent,e["event_type"],e["canonical"],e["perceived"])]+=1
                        for system in SYSTEMS:
                            hypp,_,_=text_phones(predictions[system][str(audio)],dictionary); pos=0
                            for rp,hp,op in align(mref,hypp):
                                if rp=="<INS>": continue
                                event=ref_events[pos]; pos+=1; outcome="correct" if op=="correct" else "error"; status=event["event_type"]; masr[(accent,system,status,outcome)]+=1
                                for dim,cat in dimensions(rp): masr[(accent,system,f"{status}|{dim}|{cat}",outcome)]+=1
                    rows.append(row); out.write(json.dumps(row,ensure_ascii=False)+"\n")
    assert len(rows)==3762
    scopes={a:[x for x in rows if x["accent"]==a] for a in ACCENTS}; scopes["overall"]=rows
    summaries=[summarize(sr,scope,system) for scope,sr in scopes.items() for system in SYSTEMS]; write_csv(output/"system_summary.csv",summaries)
    paired=[]
    for scope,sr in scopes.items():
        base=summarize(sr,scope,"baseline")
        for candidate in("steering","lora"):
            cand=summarize(sr,scope,candidate); wci=boot(sr,"word",candidate,args.bootstrap,args.seed); pci=boot(sr,"phone",candidate,args.bootstrap,args.seed)
            paired.append({"scope":scope,"candidate":candidate,"utterances":len(sr),"wer_delta_pp":cand["corpus_wer"]-base["corpus_wer"],"wer_delta_95ci_low":wci[0],"wer_delta_95ci_high":wci[1],"per_delta_pp":cand["per"]-base["per"],"per_delta_95ci_low":pci[0],"per_delta_95ci_high":pci[1],"improved_utterances":sum(x[f"{candidate}_word_errors"]<x["baseline_word_errors"] for x in sr),"unchanged_utterances":sum(x[f"{candidate}_word_errors"]==x["baseline_word_errors"] for x in sr),"degraded_utterances":sum(x[f"{candidate}_word_errors"]>x["baseline_word_errors"] for x in sr)})
    write_csv(output/"paired_comparisons.csv",paired)
    write_csv(output/"phone_confusions.csv",[{"accent":a,"system":s,"reference_phone":r,"hypothesis_phone":h,"operation":o,"count":n} for(a,s,r,h,o),n in sorted(confusions.items())])
    prows=[]
    for a,s,pn in sorted({k[:3] for k in pstats}):
        vals={op:pstats[(a,s,pn,op)] for op in("correct","substitution","deletion")}; total=sum(vals.values()); prows.append({"accent":a,"system":s,"phone":pn,"reference_count":total,**vals,"error_rate":(vals["substitution"]+vals["deletion"])/total})
    write_csv(output/"phone_error_rates.csv",prows)
    crows=[]
    for a,s,d,c in sorted({k[:4] for k in cats}):
        vals={op:cats[(a,s,d,c,op)] for op in("correct","substitution","deletion")}; total=sum(vals.values()); crows.append({"accent":a,"system":s,"dimension":d,"category":c,"reference_count":total,**vals,"error_rate":(vals["substitution"]+vals["deletion"])/total})
    write_csv(output/"articulatory_categories.csv",crows)
    write_csv(output/"manual_pronunciation_events.csv",[{"accent":a,"event_type":e,"canonical":c,"perceived":q,"count":n} for(a,e,c,q),n in sorted(mraw.items())])
    marows=[]
    for a,s,status in sorted({k[:3] for k in masr}):
        correct,error=masr[(a,s,status,"correct")],masr[(a,s,status,"error")]; total=correct+error; marows.append({"accent":a,"system":s,"manual_status":status,"reference_phones":total,"asr_phone_correct":correct,"asr_phone_errors":error,"asr_phone_error_rate":error/total})
    write_csv(output/"manual_annotation_asr_accuracy.csv",marows)
    payload={"method":{"phone_metric":"Text-derived ASR PER: canonical TextGrid phones vs CMUdict phones of ASR hypothesis","manual_metric":"ASR phone correctness stratified by human perceived-pronunciation event","bootstrap_replicates":args.bootstrap,"bootstrap_seed":args.seed},"coverage":{"test_utterances":len(rows),"manual_annotation_utterances":dict(mcoverage)},"system_summary":summaries,"paired_comparisons":paired}; (output/"summary.json").write_text(json.dumps(payload,indent=2))
    lines=["# Extended L2-ARCTIC ASR and Phonetic Analysis","","All 3,762 strict-fold test utterances are joined by audio path. PER is text-derived (canonical TextGrid phones versus CMUdict phones of each ASR hypothesis), not direct acoustic phone recognition. Human perceived-phone annotations are analyzed separately on 552 test utterances.","","## Aggregate results","","| Scope | System | WER (%) | CER no spaces (%) | PER (%) | Exact | OOV words |","|---|---|---:|---:|---:|---:|---:|"]
    for x in summaries: lines.append(f"| {x['scope'].title()} | {x['system']} | {x['corpus_wer']:.3f} | {x['cer_no_spaces']:.3f} | {x['per']:.3f} | {x['exact_matches']}/{x['utterances']} | {x['oov_words']} |")
    lines += ["","## Paired changes from baseline","","| Scope | Candidate | WER delta pp (95% CI) | PER delta pp (95% CI) | Improved / same / degraded |","|---|---|---:|---:|---:|"]
    for x in paired: lines.append(f"| {x['scope'].title()} | {x['candidate']} | {x['wer_delta_pp']:+.3f} [{x['wer_delta_95ci_low']:+.3f}, {x['wer_delta_95ci_high']:+.3f}] | {x['per_delta_pp']:+.3f} [{x['per_delta_95ci_low']:+.3f}, {x['per_delta_95ci_high']:+.3f}] | {x['improved_utterances']} / {x['unchanged_utterances']} / {x['degraded_utterances']} |")
    lines += ["","## Detailed saved tables","","- `per_utterance.jsonl`: paired word/character/phone errors.","- `phone_confusions.csv`: full phone confusion matrix in long form.","- `phone_error_rates.csv`: phone-wise errors.","- `articulatory_categories.csv`: place, manner, voicing, vowel height/backness/rounding.","- `manual_pronunciation_events.csv`: human pronunciation events.","- `manual_annotation_asr_accuracy.csv`: ASR accuracy on correct vs mispronounced phones.","","## Limitations","","PER uses the first CMUdict pronunciation. OOV words are represented by one `<UNK>` token and reported. Insertions have no reference articulatory class. Manual annotations cover only a subset.",""]
    (output/"REPORT.md").write_text("\n".join(lines)); print(f"Wrote extended analysis to {output}")
if __name__=="__main__": main()
