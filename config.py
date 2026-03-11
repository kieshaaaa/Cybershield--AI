
DATASET = {
    "use_real_data"    : True,          
    "real_data_path"   : "data/cicids2017.csv",  
    "label_column"     : "label",         
    "random_seed": 42
}


PREPROCESSING = {
    "test_size"        : 0.20,            
    "scale_features"   : True,            
    "handle_missing"   : "drop",          
    "encode_categoricals": True,          
}


FEATURE_SELECTION = {
    "method"           : "anova",         
    "top_k"            : 6,               
}


LOGISTIC_REGRESSION = {
    "enabled"          : True,            
    "C"                : 1.0,             
    "max_iter"         : 1000,            
    "solver"           : "lbfgs",         
    "class_weight"     : "balanced",      
    "penalty"          : "l2",            
}


RANDOM_FOREST = {
    "enabled"          : True,            
    "n_estimators"     : 100,             
    "max_depth"        : 10,              
    "min_samples_split": 2,               
    "min_samples_leaf" : 1,              
    "max_features"     : "sqrt",          
    "class_weight"     : "balanced",      
    "n_jobs"           : -1,              
}


EVALUATION = {
    "cross_val_folds"  : 5,               
    "decision_threshold": 0.5,            
    "save_plots"       : True,            
    "plots_output_dir" : "outputs/",      
    "show_plots"       : False,           
    "class_names"      : ["Benign", "Malicious"],
}
