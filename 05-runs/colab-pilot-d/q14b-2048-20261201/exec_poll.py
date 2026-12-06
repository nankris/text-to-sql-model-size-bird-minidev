import glob,os
for f in ['/content/pilot_v3.log','/content/pilot_launch.out']:
    if os.path.exists(f):
        t=open(f).read(); print(f,len(t)); print(t[-900:])
print(glob.glob('/content/**/COLLECT_READY',recursive=True))
