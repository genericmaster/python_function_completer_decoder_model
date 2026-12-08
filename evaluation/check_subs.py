import subprocess


output = subprocess.run(["python","evaluation/check.py"],capture_output=True,text=True)
print(output.stdout)