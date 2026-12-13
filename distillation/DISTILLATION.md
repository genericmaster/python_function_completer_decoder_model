# this file contains my attempt at a distilled __m  paramter model on a larger  __B model 

# methodology 
    i will attempt to do distillaton on the softmax logit  probabilitiies of the teacher model
    - for now m more my idea is a to  :
       -  save the  code parrot dataset s a file on disk reason bewing both the models can  retireve the same batches at each training step
       -  teacher model does a foward pass on n_batches  the unloads from vram
       - still have to decide on how to save the log probabilities for the student model to use
       -  student model trains  on those created log probabilites
       - and this loop gose on over and over till  training ends
       - logging will still be done  on wandb on loss,step,learning rate decay ,val loss andval steps 
       