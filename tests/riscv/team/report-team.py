#!/usr/bin/env python3
"""Verify X100 team-v1 logs and compute paired, equal-process comparisons."""
import argparse
import csv
from fractions import Fraction
from io import StringIO
from pathlib import Path
import re
from statistics import median
import sys

HEADER = ("schema,commit,kit,inputs,run,cpus,vlen_bits,kernel,governors,seed,blocks,m,n,k,"
          "round,position,threads,shift,order,method,calls,first_call_ns,elapsed_ns,"
          "before_ns,active_ns,gaps_ns,after_ns,start_skew_ns,worker_ns")
METHODS = ("fresh", "reuse")
TIMES = ("first_call","elapsed","before","active","gaps","after","start_skew")
ROUNDS, CALLS = 24, 16


def check(cond, reason):
    if not cond:
        raise ValueError(reason)


def cpu_list(value):
    check(re.fullmatch(r"(0|[1-9][0-9]{0,3})(,(0|[1-9][0-9]{0,3}))*",value), "invalid CPU list")
    cpus = list(map(int,value.split(",")))
    check(cpus==sorted(set(cpus)) and cpus[-1]<1024, "unordered, duplicate or oversized CPU")
    return cpus


def text(ids):
    return "|".join(map(str,ids))


def groups(cpus):
    return [cpus[:p] for p in sorted({p for p in (1,2,4,len(cpus)) if p<=len(cpus)})]


def shapes(cpus):
    unit=max(8,len(cpus))
    return 2*unit,8*unit,4*unit+3


def placements(ids):
    yield 0,ids
    if len(ids)>1:
        yield 1,ids[1:]+ids[:1]


def rotate(items,pair):
    n=len(items)
    start=(pair//2)*n//(ROUNDS//4)
    order=items[start:]+items[:start]
    if pair%2:
        order.reverse()
    return order


def schedule(cpus):
    for blocks in shapes(cpus):
        for r in range(ROUNDS):
            position=0
            for ids in rotate(groups(cpus),r//2):
                variants=[(shift,seq,method) for shift,seq in placements(ids) for method in METHODS]
                for slot in rotate(list(range(len(variants))),r//2):
                    shift,seq,method=variants[slot ^ (r%2)]
                    position+=1
                    yield blocks,r+1,position,len(ids),shift,seq,method


def expected_log(identity,cpus,meta=None):
    sha,kit,driver=identity
    mode="measure" if meta else "verify"
    yield f"team-v1 commit={sha} kit={kit} inputs={driver} cpus={text(cpus)} VLEN=256 mode={mode}"
    for ids in groups(cpus):
        for shift,order in placements(ids):
            name="rotated" if shift else "ascending"
            yield f"PASS set={name} order={text(order)} guarded_calls=12"
    if len(cpus)>=6:
        yield f"PASS set=six order={text(cpus[:6])} guarded_calls=12"
    if len(cpus)>=3:
        yield f"PASS set=irregular order={text(cpus[::2][::-1])} guarded_calls=12"
    yield f"PASS restricted_caller={int(len(cpus)>1)} small duplicate empty_list"
    yield "PASS partial_writes=2 no_replay restarts=2"
    yield "PASS shared_team=2x8"
    if len(cpus)>=2:
        yield "PASS disjoint_teams=2x8"
    if meta:
        yield f"run={meta[4]} kernel={meta[7]} governors={meta[8]} seed=17"
        width=sum(2 if len(ids)==1 else 4 for ids in groups(cpus))
        for blocks in shapes(cpus):
            yield f"PASS measured blocks={blocks} batches={ROUNDS*width} calls=16 warmups=3 verified_each=1"
    yield "PASS: X100 team-v1"


def verify_log(log,identity,cpus,meta=None):
    check(log.splitlines()==list(expected_log(identity,cpus,meta)), "missing, extra or mismatched stderr")


def natural(raw):
    check(re.fullmatch(r"0|[1-9][0-9]{0,18}",raw) and int(raw)<2**63, "invalid integer")
    return int(raw)


def parse(raw,log,identity,cpus):
    rows=csv.reader(StringIO(raw),strict=True)
    check(next(rows,None)==HEADER.split(","), "wrong team-v1 header")
    head=None
    data={}
    for b,r,pos,p,shift,order,method in schedule(cpus):
        row=next(rows,[])
        fixed=[*map(str,[b,b*96,128,96,r,pos,p,shift]),text(order),method,str(CALLS)]
        check(len(row)==29 and row[10:21]==fixed, f"missing, reordered or wrong batch {fixed}")
        if head is None:
            head=row[:10]
            check(head[:4]==["team-v1",*identity] and head[5:7]==[text(cpus),"256"] and head[9]=="17",
                  "wrong build, CPU set, VLEN or seed")
            check(re.fullmatch(r"[1-9][0-9]{15,18}-[1-9][0-9]{0,9}",head[4]), "invalid run ID")
            policies=head[8].split("|")
            check(len(policies)==len(cpus) and all(re.fullmatch(r"[-A-Za-z0-9_+.]{1,127}",item)
                  and item!="unknown" for item in [head[7]]+policies), "invalid kernel or governors")
        check(row[:10]==head,"environment changed")
        times=list(map(natural,row[21:28]))
        cold,elapsed,before,active,gaps,after,skew=times
        workers=list(map(natural,row[-1].split("|")))
        # Each worker contributes at least one ns per call. The last start
        # excludes skew-gaps active ns from the total available worker time.
        # Earlier starts also overlap by at least p-1-(skew-gaps) ns per call.
        adjusted=sum(workers)+skew-gaps
        check(len(workers)==p and min(workers)>=CALLS and cold>0 and
              elapsed==before+active+gaps+after and max(workers)<=active<=sum(workers)
              and (skew==gaps==0 or (p>1 and gaps<skew)) and skew+CALLS<=active+gaps
              and active+(p-1)*CALLS<=adjusted<=p*active, "invalid callback accounting")
        group=data.setdefault((b,p,shift,method),[])
        check(len(group)==r-1 and (not group or group[0]["first_call"]==cold), "repeated or inconsistent call")
        group.append(dict(zip(TIMES,times),position=pos,workers=workers))
    check(next(rows,None) is None,"extra batches")
    verify_log(log,identity,cpus,head)
    return head,data


def mad(values):
    mid=median(values)
    return median(abs(x-mid) for x in values)


def process(run,b,p,shift):
    head,data=run
    old,new=(data[b,p,shift,m] for m in METHODS)
    # A gain equal to twice MAD stays neutral. Round only for display.
    ratios=[Fraction(a["elapsed"],z["elapsed"]) for a,z in zip(old,new)]
    result=dict(ratio=median(ratios),within_mad=mad(ratios))
    for first in (True,False):
        subset=[ratio for ratio,a,z in zip(ratios,old,new) if (a["position"]<z["position"])==first]
        check(len(subset)==ROUNDS//2,"unbalanced order")
        result["fresh_first" if first else "reuse_first"]=median(subset)
    for method,group in zip(METHODS,(old,new)):
        for key in TIMES:
            divisor=1 if key=="first_call" else CALLS
            result[method+"_"+key+"_ns"]=median(t[key]/divisor for t in group)
        single=data[b,1,0,method]
        scale=median(a["elapsed"]/t["elapsed"] for a,t in zip(single,group))
        result[method+"_t1_tp"]=scale
        result[method+"_efficiency"]=scale/p
        result[method+"_gflops"]=2*b*96*128*96/result[method+"_elapsed_ns"]
        result[method+"_imbalance"]=median(max(t["workers"])*p/sum(t["workers"]) for t in group)
        result[method+"_noncallback_ns"]=median((t["elapsed"]-t["active"])/CALLS for t in group)
        result[method+"_order_ratio"]=median(a["elapsed"]/z["elapsed"]
                                             for a,z in zip(data[b,p,0,method],group))
    return result


def aggregate(runs,b,p,shift):
    items=[process(run,b,p,shift) for run in runs]
    result={key:median(x[key] for x in items) for key in items[0]}
    ratios=[x["ratio"] for x in items]
    result["between_mad"]=mad(ratios)
    result["reduction_pct"]=100*(1-1/result["ratio"])
    result.update({f"ratio_{i+1}":ratio for i,ratio in enumerate(ratios)})
    result.update({f"within_mad_{i+1}":x["within_mad"] for i,x in enumerate(items)})
    threshold=2*max(result["between_mad"],result["within_mad"])
    both=[*ratios,result["fresh_first"],result["reuse_first"]]
    direction=0
    if min(both)>1 and result["ratio"]-1>threshold:
        direction=1
    elif max(both)<1 and 1-result["ratio"]>threshold:
        direction=-1
    return result,direction


def summarize(first,retest,cpus,out):
    check(len(first)==len(retest)==3,"expected three first and three repeat processes")
    all_runs=first+retest
    check(len({head[4] for head,_ in all_runs})==6,"duplicate run ID")
    check(len({tuple(head[5:]) for head,_ in all_runs})==1,"kernel or governors changed")
    signatures={tuple(t["elapsed"] for k in sorted(data) for t in data[k]) for _,data in all_runs}
    check(len(signatures)==6,"duplicate series")
    earliest=0
    for head,data in all_runs:
        start=int(head[4].split("-")[0])
        check(start>=earliest,"overlapping, out-of-order or clock-adjusted processes")
        earliest=start+sum(batch[0]["first_call"]+sum(t["elapsed"] for t in batch)
                           for batch in data.values())
    writer=csv.writer(out,lineterminator="\n")
    header=False
    for b in shapes(cpus):
        for ids in groups(cpus):
            for shift,order in placements(ids):
                a,x=aggregate(first,b,len(ids),shift)
                z,y=aggregate(retest,b,len(ids),shift)
                if not header:
                    writer.writerow(["blocks","m","n","k","threads","shift","order","observation"]+
                                    [phase+"_"+key for phase in ("first","retest") for key in a])
                    header=True
                name="mixed-or-noisy"
                if x==y==1:
                    name="repeatable-faster"
                elif x==y==-1:
                    name="repeatable-slower"
                writer.writerow([b,b*96,128,96,len(ids),shift,text(order),name]+
                                [f"{float(t):.10g}" for phase in (a,z) for t in phase.values()])


def self_test():
    from unittest import TestCase
    t=TestCase()
    identity=["a"*40,"b"*64,"c"*64]
    for cpus in ([0],[1,3],[1,4,5],[0,1,2,3,6,7],list(range(8))):
        base="\n".join(expected_log(identity,cpus))
        verify_log(base,identity,cpus)
        t.assertRaises(ValueError,verify_log,base+"\nFAIL",identity,cpus)
        records=[]
        for i in range(1,7):
            head=["team-v1",*identity,f"{10**17+10**9*i}-{i}",text(cpus),"256","test",
                  text(["test"]*len(cpus)),"17"]
            table=[HEADER.split(",")]
            for b,r,pos,p,shift,order,method in schedule(cpus):
                fixed=[*map(str,[b,b*96,128,96,r,pos,p,shift]),text(order),method,"16"]
                old,new={16:(200,100),64:(100,200),35:(100,100)}[b]
                ns=(old if method=="fresh" else new)*i
                table.append(head+fixed+[str(ns),str(ns),str(ns-80),"80","0","0","0",text([80]*p)])
            log="\n".join(expected_log(identity,cpus,head))
            raw="\n".join(",".join(row) for row in table)
            records.append(parse(raw,log,identity,cpus))
        out=StringIO()
        summarize(records[:3],records[3:],cpus,out)
        for (b,p,shift,method),group in records[0][1].items():
            if method=="fresh":
                other=records[0][1][b,p,shift,"reuse"]
                for j in range(ROUNDS):
                    t.assertEqual(group[j]["position"],other[j^1]["position"])
                    width=sum(2 if len(ids)==1 else 4 for ids in groups(cpus))
                    t.assertEqual(group[j]["position"]+group[j^2]["position"],width+1)
        collision=list(records[3][0])
        collision[4]=records[2][0][4].split("-")[0]+"-4"
        t.assertRaises(ValueError,summarize,records[:3],[(collision,records[3][1]),*records[4:]],cpus,StringIO())
        total=2*len(groups(cpus))-1
        for label in ("repeatable-faster","repeatable-slower","mixed-or-noisy"):
            t.assertEqual(out.getvalue().count(label),total)
        if len(cpus)==1:
            import copy
            boundary=copy.deepcopy(records[:3])
            for _,group in boundary:
                for i,item in enumerate(group[16,1,0,"fresh"]):
                    item["elapsed"]=(10+i%3)*1000
                for item in group[16,1,0,"reuse"]:
                    item["elapsed"]=9000
            # Improvement equals twice MAD exactly and must stay neutral.
            t.assertEqual(aggregate(boundary,16,1,0)[1],0)
        t.assertRaises(ValueError,summarize,records[:3],records[:3],cpus,StringIO())
        dup=(records[0][0],records[5][1])
        t.assertRaises(ValueError,summarize,[dup,*records[1:3]],records[3:],cpus,StringIO())
        for j in (1,3,5,6,10,15,18,19,20,21,22,23,24,25,26,27,28):
            original=table[1][j]
            table[1][j]="0" if original!="0" else "1"
            wrong="\n".join(",".join(row) for row in table)
            t.assertRaises(ValueError,parse,wrong,log,identity,cpus)
            table[1][j]=original
        for bad,errors in [(raw[:raw.rfind("\n")],log),(raw+"\nextra",log),(raw,log[:-1])]:
            t.assertRaises(ValueError,parse,bad,errors,identity,cpus)
    print("PASS: team-v1 synthetic accounting, rotation, paired logs and independent processes")


def main():
    if sys.argv[1:]==["--self-test"]:
        self_test()
        return
    parser=argparse.ArgumentParser()
    for name in ("commit","kit-sha256","driver-sha256","cpus"):
        parser.add_argument("--"+name,required=True)
    parser.add_argument("--verify-log",type=Path)
    parser.add_argument("--pair",type=Path,nargs=2,metavar=("CSV","LOG"))
    parser.add_argument("--first",type=Path)
    parser.add_argument("--retest",type=Path)
    args=parser.parse_args()
    identity=[args.commit,args.kit_sha256,args.driver_sha256]
    check(all(re.fullmatch("[a-f0-9]{"+str(n)+"}",s) for n,s in zip((40,64,64),identity)),
          "wrong commit or digest format")
    cpus=cpu_list(args.cpus)
    def pair(raw,log):
        return parse(raw.read_text(),log.read_text(),identity,cpus)
    if args.verify_log:
        verify_log(args.verify_log.read_text(),identity,cpus)
    if args.pair:
        pair(*args.pair)
    if args.first or args.retest:
        check(args.first and args.retest,"need both sample directories")
        def group(folder):
            return [pair(folder/f"{i}.csv",folder/f"{i}.log") for i in range(1,4)]
        summarize(group(args.first),group(args.retest),cpus,sys.stdout)
    else:
        check(args.verify_log or args.pair,"supply verification log, sample pair or both phases")
        print("PASS: team-v1 verified supplied records")


if __name__=="__main__":
    main()
