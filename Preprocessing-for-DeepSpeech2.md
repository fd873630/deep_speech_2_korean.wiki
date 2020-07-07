# Preprocessing for DeepSpeech2

본 글은 AI Hub에서 제공하는 '한국어 음성데이터'를 SeanNaren의 deepspeech.pytorch에 돌릴 수 있도록 학습을 진행한 글입니다.
AI Hub 음성 데이터는 다음 링크에서 신청 후 다운로드 하실 수 있습니다.

AI Hub 한국어 음성 데이터 : http://www.aihub.or.kr/aidata/105

# Preprocessing for txt

AI hub의 txt 파일은 '한국어 음성'에 맞는 전사 규칙을 가지고 있습니다.
AI Hub '한국어 음성' 전사 규칙 : http://aihub.or.kr/node/542

다음과 같은 전사 규칙을 해결하기 위해서 Reference의 코드들을 응용하여 전처리하였습니다.

pre_processing_for_AI_hub_data.py

위의 과정을 끝내면 < % > 특수문자가 남게되는데, 해당 특수문자는 '프로', '퍼센트' 두 가지 발음이 가능하므로 
직접 확인한 결과 총 8개의 파일에서 등장했고, 4개의 **'프로'**와 4개의 '퍼센트' 이루어지는 것을 확인하고 수작업으로 변환했다.
-> 087797, 215401, 284574, 397184, 501006, 502173, 542363, 581483

그 후 라벨링을 통하여 json파일을 생성하였습니다.

labels_korean.json 

# change pcm to wav

범용성을 위해서 pcm 파일을 wav로 변환하였습니다.

pcm_to_wav.py

channels = 1, bit_depth = 16 , sampling_rate = 16000

# split data by train, test, val

AI_hub의 데이터에 대한 csv를 만들었습니다.

make_csv_for_AI_hub.py

1 ~ 622545를 랜덤하게 섞어 98%는 train dataset , 2%는 test dataset, 2%는 validation dataset을 만들었습니다.

random_csv.py

# Reference

https://github.com/sooftware/KoSpeech/wiki/Preparation-before-Training

다시 한번 자료 작성에 도움주신 Kim Soohwan님께 감사드립니다.