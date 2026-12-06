import subprocess,time
p=subprocess.Popen("cd /content && nohup python3 script_embedded.py > /content/pilot_launch.out 2>&1 &",shell=True)
time.sleep(20)
print(open('/content/pilot_launch.out').read()[-1500:])
