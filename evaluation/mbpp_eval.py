from  datasets import load_dataset
import ast
import json

mbpp_ds = load_dataset("google-research-datasets/mbpp",split = "test")


"""format the dataset to def(..): docstring structure"""

def dataset_formatter(dataset):
    for index,row in enumerate(dataset.take(500)):
        reformated_function =""
        function_change = ""
        code=row["code"]
        print(code)
        docstring = '"""'+row["text"]+'"""'
        docstring_parser = ast.parse(docstring)
        parser =ast.parse(code)
        for _ in parser.body:
            if not isinstance(_,ast.FunctionDef):
                reformated_function = reformated_function+"\n"+ast.unparse(_)
            else:
                _.body = docstring_parser.body
                function_change=ast.unparse(_)
        prompt = reformated_function+"\n"+function_change
        print(f"{index} : {prompt}")
        with open(file="evaluation/datasets/mbpp_dataset.jsonl",mode='a',encoding='utf-8') as f:
                 example ={"id":index,"prompt":prompt,"tests":row["test_list"]}
                 example_dict=json.dumps(example)
                 f.write(example_dict+"\n")
        

      
       
    
