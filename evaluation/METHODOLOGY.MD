## USE MBPP DATASET AS A first base to  check how well the model completes basic  functon completion tasks in python

 - early assumptions as of now is that the  doctring will effect model perfomance because the phrasing is vastly different from what  it saw in training 
- on first iteration 50% of code did not hit the max_length limit (250 examples produces eot token then stopped)
- from 250 examples 249 where able to parse on the python parser  and 1 failed(unxepected  comma error)
- next is to check from 349 examples how many are runnable code
- from 249 examples that parsed only 5 were actual runnable correct code ,6 where lucky correct passses on tests  that would have failed for otther cases , the rest all failed the test

## hypothesis:
 ### h1: model is only follows docstring if function header is not frequently seen in training
        ** STATEMENT** - when function header  is from frequently seen examples from dataset source the model ignores whatever the docstring says

        **Measure** -  take a large batch of common functions and contaminate  docstring and keep other the same

        **Groups** -    
