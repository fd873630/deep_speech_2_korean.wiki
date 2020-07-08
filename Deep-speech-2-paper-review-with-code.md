# Deep speech 2
본 글은 Deep Speech 2: End-to-End Speech Recognition in English and Mandarin를 읽고 간단히 정리한 글입니다.

논문 링크 : https://arxiv.org/abs/1512.02595

# Model Architecture

본 논문에서는 recurrent layer와 convolutional layer 포함하여 최대 11개의 계층을 가지는 architecture를 살펴본다고 합니다. 
deep speech 모델은 연산량이 많이 때문에 최적화 및 연산이 중요하다고 강조하고 있습니다.
모델을 성공적으로 최적화하기 위해 우리는 RNN에 대해 Batch Normalization과 새로 도입한 SortaGrad를 사용한다고 하고 다음과 같은 방법으로 계산량을 약 3배 감소시킨다고 합니다. 이러한 방법들은 CTC와 잘 작동하기 위해서는 약간의 수정이 필요하다고 합니다.
마지막으로, bidirectional recurrent layers를 사용하지만 unidirectional recurrent layers만을 사용하여 더 좋은 결과를 냈다고 합니다.

## Preliminaries

<div>
<img width="400" src="https://user-images.githubusercontent.com/43025347/86789998-e1938d80-c0a2-11ea-8afb-296a532dae28.png">
</div>

DS2 system의 architecture는 다음과 같습니다.
training set은 X = {(x(1), y(1)), (x(2), y(2)),...} 이런식으로 세팅되어 있습니다.
x는 single utterance이고 y는 label

## Batch Normalization for Deep RNNs
효과적으로 최적화 하기위해서 batch normalization을 한다고 합니다.  
  
Batch Normalization이란?  
  
<div>
<img width = "300" src = "https://user-images.githubusercontent.com/43025347/86879169-822a9180-c125-11ea-91bd-0be3be1ccc93.png">
</div>  
  
Var: 분산 E: 평균 r, b : learnable parameters  
  
<div>
<img width = "300" src = "https://user-images.githubusercontent.com/43025347/86879981-fdd90e00-c126-11ea-94a2-9a8a36a615cc.png">
</div>  
  
 -> 기존의 batch normalization인 미니 배치의 single time-step에 걸친 축적은 효과가 없다고 합니다.  
  
<div>
<img width = "300" src = "https://user-images.githubusercontent.com/43025347/86880001-03365880-c127-11ea-8542-0ceabf68aa37.png">
</div>  
  
 -> 위의 문제를 해결하기 위해서 sequence-wise normalization을 사용한다.  
  
<div>
<img width = "500" src = "https://user-images.githubusercontent.com/43025347/86880626-eb130900-c127-11ea-9afb-e334f2762ec8.png">
</div>  
  
위의 그림에서 확인할수 있듯이 깊은 모델일수록 sequence-wise normalization이 효과가 좋다고 합니다.
  
하지만 여기에서도 문제점이 있는데 바로 training에서는 학습이 잘되지만 sigle utterance만 들어가는 ASR시스템에서 결과가 좋지 못하다는 것입니다.
그래서 여기에서는 각각의 뉴런을 normalize하는 방법을 사용한다고 합니다.(train동안 수집된 뉴련의 (평균과 분산)의 평균을 저장)

data/model.py -> class SequenceWise
(rnn = BatchRNN(input_size=rnn_input_size, hidden_size=rnn_hidden_size, rnn_type=rnn_type,                       bidirectional=bidirectional, batch_norm=False) 기본 설정이 bath_norm 안하는것 같은데 그러면 따로 저장하는곳을 찾아야 되는데?? 추후 찾아볼 예정)


(작성중 입니다.)