#!/usr/bin/env python3
"""Recompute manuscript Tables 2–4 from the original per-run JSON files.
Uses sample SD (n-1); no training or inference is performed.
"""
from pathlib import Path
import csv, json, statistics
ROOT=Path(__file__).resolve().parents[1]
MODELS=('MobileNetV3Small','NASNetMobile','MobileNetV2','MobileNetV3Large','EfficientNetB0','EfficientNetV2B0')
# Accuracy is recorded as a fraction; display in percent. Gap is in percentage points.
FIELDS={
 'peak_val_accuracy_pct':('peak_validation_accuracy',100),
 'train_accuracy_best_loss_pct':('training_accuracy_at_best_loss',100),
 'val_accuracy_best_loss_pct':('validation_accuracy_at_best_loss',100),
 'test_accuracy_pct':('test_accuracy',100),
 'macro_precision':('test_precision_macro',1),'macro_recall':('test_recall_macro',1),
 'macro_f1':('test_f1_macro',1),'macro_roc_auc':('test_roc_auc_ovr_macro',1),
 'weighted_precision':('test_precision_weighted',1),'weighted_recall':('test_recall_weighted',1),
 'weighted_f1':('test_f1_weighted',1),'weighted_roc_auc':('test_roc_auc_ovr_weighted',1),
 'tf_model_fps':('batch1_model_fps',1),'tf_e2e_fps':('batch1_stored_image_e2e_fps',1),
 'tf_mean_latency_ms':('batch1_model_latency_mean_ms',1),'tf_p95_latency_ms':('batch1_model_latency_p95_ms',1),
 'tf_sustained_fps':('sustained_model_fps',1),'tflite_model_fps':('tflite_model_fps',1),
 'tflite_e2e_fps':('tflite_stored_image_e2e_fps',1),'tflite_mean_latency_ms':('tflite_latency_mean_ms',1),
 'tflite_p95_latency_ms':('tflite_latency_p95_ms',1),'training_seconds':('training_seconds',1),
 'max_training_temp_c':('max_training_temp_c',1),'max_tf_inference_temp_c':('max_inference_temp_c',1),
 'max_tflite_inference_temp_c':('tflite_inference_temp_max_c',1),
 'total_parameters':('total_parameters',1),'trainable_parameters':('trainable_parameters',1),
 'keras_mb':('keras_model_size_mb',1),'tflite_mb':('tflite_file_mb',1),
}
def save(p,rows):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 runs=[];summary=[]
 for m in MODELS:
  group=[]
  for seed in (1,2,3):
   d=json.loads((ROOT/'models'/m/f'seed_{seed}'/'run_metrics.json').read_text())
   assert d['model']==m and d['seed']==seed and d['tflite_status']=='verified'
   r={'model':m,'seed':seed,**{k:d[v]*scale for k,(v,scale) in FIELDS.items()}}
   r['generalization_gap_pp']=abs(d['training_accuracy_at_best_loss']-d['test_accuracy'])*100
   group.append(r)
  runs.extend(group); row={'model':m,'n_seeds':len(group)}
  for k in list(FIELDS)+['generalization_gap_pp']:
   vals=[r[k] for r in group];row[k+'_mean']=statistics.mean(vals);row[k+'_sd']=statistics.stdev(vals)
  row['tflite_to_tf_model_fps_ratio']=row['tflite_model_fps_mean']/row['tf_model_fps_mean']
  summary.append(row)
  save(ROOT/'models'/m/'summary'/'manuscript_metrics_per_run.csv',group)
  save(ROOT/'models'/m/'summary'/'manuscript_metrics_mean_sd.csv',[row])
 save(ROOT/'comparison'/'manuscript'/'manuscript_metrics_per_run.csv',runs)
 save(ROOT/'comparison'/'manuscript'/'manuscript_metrics_mean_sd.csv',summary)
 print(f'{len(runs)} runs and {len(summary)} model summaries written.')
if __name__=='__main__':main()
