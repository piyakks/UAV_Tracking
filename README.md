# TrackFormer for UAV Swarm Tracking (Fine-tuning AND Adapter)

드론 객체 추적 모델 
## Environment
- **OS:** Ubuntu 20.04  
- **Python:** 3.10.18  
- **PyTorch:** 2.0.1  
- **CUDA:** 11.7  
- **GPU:** RTX 3090 24GB
- 
## 1. 데이터
사전학습 모델(mot17_crowdhuman_deformable_multi_frame.pth), [TrackFormer](https://github.com/timmeinhardt/trackformer)

데이터: [UAVSwarm-dataset](https://github.com/UAVSwarm/UAVSwarm-dataset)

```bash 
python src/generate_coco_from_uavswarm.py
```

## 2. Full fine-tuning
    python -m torch.distributed.launch --nproc_per_node=2 --use_env src/train.py with \
      mot17 deformable multi_frame tracking \
      resume=models/mot17_crowdhuman_deformable_multi_frame/checkpoint_epoch_40.pth \
      output_dir=models/uavswarm_deformable \
      mot_path_train=''  mot_path_val='' \
      train_split='' val_split='' \
      tracking_eval=False epochs=20 batch_size=2

## 3.  Adapter(PEFT)
    python -m torch.distributed.launch --nproc_per_node=2 --use_env src/train_adapter.py with \
      mot17 deformable multi_frame tracking \
      resume=models/mot17_crowdhuman_deformable_multi_frame/checkpoint_epoch_40.pth \
      output_dir='' \
      mot_path_train='' mot_path_val='' \
      train_split='' val_split=''
      tracking_eval=False epochs=20 batch_size=2 lr=1e-3
      

## 4. inference
```bash
python src/track.py with \
    obj_detect_checkpoint_file= \
    dataset_name= \
    data_root_dir=. \
    output_dir= \
```
## 정량 평가
- train: 2,808장 (객체 21,178개), val: 622장 (객체 3,700개), test: 5,754장 (36개 비디오, 객체 37,947개)
  
BaseLine:TrackFormer

| Method | Trainable Params | MOTA ↑ | IDF1 ↑ | MT ↑ | ML ↓ | FP ↓ | FN ↓ | ID Sw. ↓ |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fine-tuning | 45.12M | **72.7** | **81.6** | **231** | **28** | **5,017** | **5,279** | **81** |
| Adapter (PEFT) | **10.15M** | 63.8 | 76.1 | 214 | 31 | 7,485 | 6,160 | 95 |
| Decoder only | 9.93M | 22.5 | 54.8 | 129 | 114 | 12,971 | 16,379 | 67 |

- 공통 설정: 20 epoch, batch size 2, RTX 3090 2장.
- adapter 추가 파라미터 0.22M

## 결과 시각화
좌:Full fine-tuning
우: adapter(PEFT)

https://github.com/user-attachments/assets/6e2e760f-1100-418d-bbf7-ad21ea6ac341

https://github.com/user-attachments/assets/7afe5a2c-5a72-4165-a766-539b09fe620e

https://github.com/user-attachments/assets/83b7a892-edba-440f-9188-447e508636c5
## 5.결론
비록 Full Fine-tuning이 가장 높은 성능을 보여주지만, Adapter(PEFT)는 약 1/4 수준의 학습 파라미터만으로도 비교적 우수한 성능을 확보할 수 있었으며 정성평가 또한 큰 차이를 보이지않았습니다. 반면 Decoder Only는 학습 파라미터 수가 Adapter와 유사함에도 성능 상승을 보이지 않았습니다.

결과적으로 Adapter(PEFT)는 적은 학습파라미터 만으로도 일정 수준의 추적 성능을 확보할 수 있음을 확인했습니다.


##

## Acknowledgements

- [TrackFormer](https://github.com/timmeinhardt/trackformer) (Meinhardt et al., CVPR 2022): 모델과 학습 코드
- [UAVSwarm Dataset](https://github.com/UAVSwarm/UAVSwarm-dataset) (Wang et al., Remote Sensing 2022): 데이터
