"""Evaluate a saved Keras model on a held-out test directory."""
import os,json,argparse
import numpy as np,pandas as pd,tensorflow as tf
from sklearn.metrics import classification_report,confusion_matrix
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data_dir",required=True); p.add_argument("--model_path",default="model/best_model.keras")
    p.add_argument("--class_names_path",default="model/class_names.json"); p.add_argument("--output_dir",default="evaluation")
    a=p.parse_args(); os.makedirs(a.output_dir,exist_ok=True)
    with open(a.class_names_path,encoding="utf-8") as f: names=json.load(f)
    ds=tf.keras.utils.image_dataset_from_directory(os.path.join(a.data_dir,"test"),class_names=names,image_size=(300,300),batch_size=32,shuffle=False,label_mode="int")
    model=tf.keras.models.load_model(a.model_path)
    loss,acc=model.evaluate(ds,verbose=1); y=np.concatenate([labels.numpy() for _,labels in ds])
    pred=np.argmax(model.predict(ds,verbose=1),axis=1)
    report=classification_report(y,pred,target_names=names,output_dict=True,zero_division=0)
    pd.DataFrame(report).transpose().to_csv(os.path.join(a.output_dir,"classification_report.csv"))
    pd.DataFrame(confusion_matrix(y,pred),index=names,columns=names).to_csv(os.path.join(a.output_dir,"confusion_matrix.csv"))
    with open(os.path.join(a.output_dir,"summary.json"),"w") as f: json.dump({"test_accuracy":float(acc),"test_loss":float(loss),"num_classes":len(names)},f,indent=2)
    print(f"Test accuracy: {acc*100:.2f}%")
if __name__=="__main__": main()
