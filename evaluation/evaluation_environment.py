import json
import ast
import subprocess

dataset=[]
with open("evaluation/datasets/baseline_eval_code.jsonl",mode="r") as file:
        for example in file:
            row =  json.loads(example)
            dataset.append(row)
        
not_hit_limit_dataset=[]
def hit_limit_or_not(dataset):
    "figures out proportion of code that hit_limit vs produced an end of code token"
    total_examples = len(dataset)
    hit_limit_counter =0
    for index in dataset:
        if index["hit_limit"]==True:
            print(index["model_code"])
            hit_limit_counter+=1
        else:
            not_hit_limit_dataset.append({"code":index["model_code"],"tests":index["tests"]})
    return f" hit_limit = {hit_limit_counter/total_examples}, not_hit_limit ={1-hit_limit_counter/total_examples}"
    
    
def does_code_parse(dataset):
    passed_parse =0
    total = len(dataset)
    for index,example in enumerate(dataset):
        try:
            if ast.parse(example["code"]):
                passed_parse+=1
                
        except Exception as e:
            print(example["code"])
            not_hit_limit_dataset.pop(index)
            print(e)
    
    return    f"parsed : {passed_parse/total}, not parsed : {1- passed_parse/total}"        

print(hit_limit_or_not(dataset))
print(does_code_parse(not_hit_limit_dataset))
with open("evaluation/datasets/parsed_code.jsonl",mode="w") as file:
    for index,row in enumerate(not_hit_limit_dataset):
         example_dict = {"id":index,"parsed_code":row}
         example_dict=json.dumps(example_dict)
         file.write(example_dict+"\n")

def does_code_run_no_asserts(dataset):
    "run each function on its test inputs without comparing results, to measure how much of the code runs without errors"
    total = len(dataset)
    code_ran = 0
    for row in dataset:
        # keep only the call from each test: "assert f(x) == y" -> "f(x)"
        calls = [ast.unparse(ast.parse(test).body[0].test.left) for test in row["tests"]]
        with open("evaluation/runnable_code_envoronment.py", "w") as f:
            f.write(row["code"] + "\n" + "\n".join(calls))
        try:
            process = subprocess.run(["python", "evaluation/runnable_code_envoronment.py"], capture_output=True, timeout=15)
            if process.returncode == 0:
                code_ran += 1
        except subprocess.TimeoutExpired as e:
            print(f"hit time limit :{e}")

    return f"code_ran : {code_ran/total}, code_failed_run : {1 - code_ran/total}"
     
def does_code_run(dataset):
    "implememnt a test samples as well as timeout for all relevant code in the dataset and get a measure of how much of the code is runnable"
    total=len(dataset)
    code_pass_run =0
    for row in dataset:
        with open("evaluation/runnable_code_envoronment.py", "w") as f:
            f.write(row["code"]+"\n"+row["tests"][0])
        try:
            process=subprocess.run(["python","evaluation/runnable_code_envoronment.py"],capture_output=True,timeout=15)
            if process.returncode==0:
                code_pass_run+=1
                
        except subprocess.TimeoutExpired as e:
            print(f"hit time limit :{e}")
            
    return f"code_passed : {code_pass_run/total}, code_failed_run : {1- code_pass_run/total}"  
            
print(does_code_run_no_asserts(not_hit_limit_dataset))       
print(does_code_run(not_hit_limit_dataset))  
            