# Deep speech 2
본 글은 Deep Speech 2: End-to-End Speech Recognition in English and Mandarin를 읽고 간단히 정리한 글입니다.

논문 링크 : https://arxiv.org/abs/1512.02595

# Model Architecture

본 논문에서는 recurrent layer와 convolutional layer 포함하여 최대 11개의 계층을 가지는 architecture를 살펴본다고 합니다. 
deep speech 모델은 연산량이 많이 때문에 최적화 및 연산이 중요하다고 강조하고 있습니다.
모델을 성공적으로 최적화하기 위해 우리는 RNN에 대해 Batch Normalization과 새로 도입한 SortaGrad를 사용한다고 하고 다음과 같은 방법으로 계산량을 약 3배 감소시킨다고 합니다. 이러한 방법들은 CTC와 잘 작동하기 위해서는 약간의 수정이 필요하다고 합니다.
마지막으로, bidirectional recurrent layers를 사용하지만 unidirectional recurrent layers만을 사용하여 더 좋은 결과를 냈다고 합니다.

# Preliminaries

<div>
<img width="400" src="https://user-images.githubusercontent.com/43025347/86789998-e1938d80-c0a2-11ea-8afb-296a532dae28.png">
</div>

DS2 system의 architecture는 다음과 같습니다.
training set은 X = {(x(1), y(1)), (x(2), y(2)),...} 이런식으로 세팅되어 있습니다.  
(x = single utterance, y = label)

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
그래서 여기에서는 각각의 뉴런을 normalize하는 방법을 사용한다고 합니다.(train동안 수집된 뉴련의 (평균과 분산)의 평균을 저장) -> 이 부분은 코드에 없는것 같음 추후에 다시 찾아봐야 함

data/model.py -> class SequenceWise

(맨처음 rnn layer는 다음과 같이 batch_norm을 안함, 이유는 추후에 찾아보고 올리겠습니다!)


## SortaGrad
길이가 긴 예제를 학습하는 방법에는 기존에는 truncating backpropagation이 쓰였다고 합니다.
하지만 위의 방법은 독립적으로 긴 term을 이해할 수 있는 성능을 제한 시킨다는 문제점이 있다고 합니다.
그래서 위의 문제를 해결하기 위해서 본 논문에서는 SortaGrad라는 방법을 사용하기로 하였습니다.
  
간단히 얘기하자면 어려운(긴 거) 먼저 학습시키자! 라는 방법입니다.
1) In the first training epoch, we iterate through the training set in increasing order of the length of the longest utterance in the minibatch.
- 첫번째 에폭에서 미니 배치 안에서 작은순서에서 긴 순서대로 배치하여서 학습시킨다.
  
2) After the first epoch, training reverts back to a random order over minibatches
- 첫번째 에폭이 끝나면 다시 랜덤학습으로 돌아간다
 
특히 SortaGrads는 batch norm이 없는 네트워크에서 좋은 결과를 낸다고 합니다. (batch norm을 안하면 numerically 덜 안정하기 때문)


참고 : https://simonjisu.github.io/nlp/2018/07/05/packedsequence.html

## Comparison of simple RNNs and GRUs
language 와 speech의 최근 연구에 따르면 RNN 보다는 GRU와 LSTM을 주로 사용한다고 합니다.

본 모델에서도 GRU를 사용한 모델이 simple RNN보다 잘 나온다는것을 확인했다고 합니다. 하지만 밑에서도 나와있듯이 5개 이상의 layer를 가진 GRU 네트워크는 성능을 크게 향상 시키지 못하는것을 확인 할 수 있었습니다. 저자는 다음과 같은 결과가 나온 이유는 전체 매개변수 수를 일정하게 유지하기 위해서 1층의 recurrent layer의 hidden unit 1728개를 7개의 recurrent layer의 hidden unit 768개로 얇아졌기 때문이라고 주장하고 있습니다.
<div>
<img width = "500" src = "https://user-images.githubusercontent.com/43025347/87110605-61d41180-c2a2-11ea-9c98-a1796656326e.png">
</div> 

However, in later results (Section 6) we find that as we scale up the model size, for a fixed computational budget the simple RNN networks perform slightly better.   
-> 하지만 fixed computational budget을 위해 모델을 키울때 simple RNN network가 좀더 좋은 성능을 내는것을 확인할 수 있었다고 합니다.

## Frequency Convolutions
기존의 음성파일은 길이가 길고 잡음도 섞여 있기 때문에 모든 스펙토그램을 그대로 쓰는것은 좋지 못하다고 판단하고 앞단에 Convolution 층을 추가해 다음과 같은 문제를 해결했다고 합니다.  
또한 2D Convolution과 1D Convolution을 테스트 해본 결과 1D Convolution은 아주 조금의 성능향상이 있었고 2D Convolution은 특히 소음이 많은 환경에서 큰 성능 향상을 제공하였다고 합니다.  
<div>
<img width = "700" src = "https://user-images.githubusercontent.com/43025347/87115666-d9a83900-c2ae-11ea-9ba9-565543735ac1.png">
</div> 
  
(최근 들어서는 LAS 논문에서도 encoder 부분을 plstm을 사용하지 않고 CNN층을 사용하는것을 확인할 수 있습니다.)

## Striding

위에서도 말했듯이 음성 데이터는 매우 길이가 길기 때문에 훈련을 가속화하기 위해 여러가지 방법을 사용하는데 대표적으로 사용하는것이 다운 샘플링 방법입니다. 하지만 이러한 다운 샘플링은 계산 횟수와 시간은 줄어들지만 성능은 저하되는것을 확인 할 수 있다고 합니다.

본 논문에서는 중국어를 학습할때는 (striding in the straightforward way.)를 사용하였지만 영어에서는 least one time-step per output character 와 수많은 알파벳이 time-step에 들어있을 확률이 매우 높기 때문에 정확도가 떨어지는 문제가 발생한다고 합니다. 이것을 극복하기 위해서 labelling함으로써 단순한 알파벳뿐만 아니라 [th, e, space, ca, t, space, sa, t] 다음과 같이 라벨링을 하여서 사용한다고 합니다.

## Row Convolution and Unidirectional Models
Bidirectional RNN은 모든 값들이 들어가야함으로 online이나 low-latency를 요구하는 환경에서는 사용을 할 수 없는데 이 논문에서는 이러한 문제를 해결하기 위해서 단방향 새로운 단방향 구조를 제안하였습니다.

새로운 단 방향 구조는 row convolution이라고 합니다. row convolution은 time-step에서 정확한 예측을 하기 위해서 미래 정보에서 일부분만 있으면 된다는 가정을 하고 고안되었다고 합니다.

<div>
<img width = "700" src = "https://user-images.githubusercontent.com/43025347/87117449-8ab0d280-c2b3-11ea-9a9d-a9498ebd2882.png">
<img width = "500" src = "https://user-images.githubusercontent.com/43025347/87117486-a320ed00-c2b3-11ea-8dc9-58e9c1884675.png">
</div> 
  
deepspeech_pytorch/model.py -> class Lookahead 
  
## Language Model
(LM은 생략 하겠습니다! 추후 공부후에 추가하도록 하겠습니다)

## Adaptation to Mandarin
(Mandarin 부분도 생략하겠습니다. 이 부분은 한번 읽어보시면 될것 같습니다.)

# Training Data
딥러닝 시스템은 라벨이 부착된 훈련 데이터를 필요로 하는데 본 논문에서는 공개 데이터셋을 이용했다고 합니다.
  
## Dataset Construction
여러 데이터를 종합해서 살펴 보았더니 (English-3600 hours, Mandarin-1400 hours)중에서 long audio clip 과 noisy transcription이 생성된 사실을 발견했다고 합니다. 그러한 데이터들은 몇 분에서 몇 시간 이상이고 Training 동안에 RNN을 unroll 하는것은 비현실적이기 때문에 새로운 파이프라인(segmentation and filtering)을 추가했다고 합니다. 이 파이프라인을 통해 shorter utterance 와 erroneous transcription을 만들었다고 합니다.  
  
파이프 라인의 첫번째는 CTC로 훈련된 기존의 bidirectional RNN 모델을 사용하여 오디오 frame에 맞춰 transcription을 align하는것입니다.  
<div>
<img width = "400" src = "https://user-images.githubusercontent.com/43025347/87122314-999d8200-c2bf-11ea-98bb-79420e18dae7.png">
</div> 
audio-transcript pair가 (x, y) 다음과 같은 pair할때 다음과 같이 maximize되는것을 확인할 수 있는데 이것은 근본적으로 CTC로 훈련된 RNN 모델을 사용한 Viterbi alignment라고 합니다.  
원래 CTC는 어느정도의 지연 후에 모든 문자를 방출하는데 이런 경우는 unidirectional RNN에서 발생한다고 합니다. 하지만 bidiriectional RNN은 정확한 alignment를 만들어 내는것을 알아냈다고 합니다.   
  
파이파라인의 마지막은 잘못 alignment된것을 제거하는것 입니다.
(추후에 추가)

## Data Augmentation
노이즈를 추가하여서 훈련 데이터의 크기를 증가시켰다고 합니다. 하지만 너무 많은 소음의 증가는 최적화를 어렵게 하고 더 나쁜 결과를 초래할 수 있어 무작위로 선택된 발언의 40%만 더하는 것이 좋은결과를 내는것을 확인하였다고 합니다.

## Scaling Data
Data 양을 증가 시키면 더욱 WER이 줄어드는것을 확인 할 수 있다고 합니다. 특히 데이터를 수집할때 다양한 스피커, 배경잡음 , 환경 및 마이크 하드웨어를 포함하여 여러자지의 음성 컨텍스트의 수를 늘리는것 또한 좋은 결과를 얻을수 있을것이라고 본 저자는 추정하고 있습니다. 
<div>
<img width = "400" src = "https://user-images.githubusercontent.com/43025347/87128135-133a6d80-c2ca-11ea-813d-848e56c9c7b5.png">
</div> 

# Results
본 논문에서는 실제 적용 가능성을 확인하기 위해 내부 데이터셋과 외부 데이터 셋을 사용했다고 합니다.

* hyperparameter  
-학습 epoch : 20  
-optimizer : stochastic gradient descent with Nesterov momentum (momentum 0.99)
-minibatch size : 512  
-learning rate : [1x10^-4, 6x10^-4] annealed by a constant factor of 1.2 after each epoch

## English
실험 결과 최상의 결과를 내는 DS2 모델은 3개의 2D convolution layer 와 7개의 rnn layer, batch normalization과 함께 1개의 fully-connected layer, 총 11개의 layer로 구성되어있다고 합니다. 직접 사람의 인식 수준과 비교해 보았을때 거의 인간 수준의 성과를 낸다고 합니다.

### Model Size 
<div>
<img width = "400" src = "https://user-images.githubusercontent.com/43025347/87391944-9cadb080-c5e6-11ea-8a53-d6321d84143c.png">
</div> 
  
당연하게도 파라미터의 개수 즉 모델 사이즈를 크게 하면 할수록 효과가 좋게 나오는것을 확인 할 수 있습니다. 또한, 앞에서 언급한대로 파라미터의 값을 최대 1억개이상으로 늘리면 GRU보다 simple RNN이 조금이지만 더 나은 성능을 발휘하고 속도도 좀더 빠르다고 합니다. (stride는 3, bigram으로 출력)

### Read Speech, Accented Speech, Noisy Speech
본 논문에서는 모델의 실제 적용성을 확인하기 위해서 여러 데이터 셋을 이용하여 확인하였다고 합니다.  
  
1. Read Speech test set - 4개의 테스트 세트 중 3개 테스트 세트에서 인간을 능가한다고 합니다.  
2. Accented Speech - 억양차이를 가지는 테스트 세트인데 인도억양을 제외한 모든 데이터 셋인데 DS1보다 좋은 결과를 냈다고 합니다.  
3. Noisy Speech - 노이즈가 없을 때의 성능은 인간을 능가하지만 노이즈가 많이 있을 때는 인간보다 성능이 낮게 나오는것을 확인할 수 있다고 합니다.

# Conclusion
기존 DS1 보다 더 많은 데이터와 더 큰 모델을 활용함으로써 인간의 성능과의 격차를 줄였다는것을 확인하였다고 합니다. 또한 기존의 전통적인 방법과 다르게 새로운 언어에 빠르게 적용될 수 있다는 것을 확인하였다는것을 확인하였다고 합니다. 저자는 음성 인식을 위한 end-to-end 딥러닝의 가치를 확인 하였고 기술들이 확장될 것이라고 생각한다고 결론지었습니다.

# 간단한 리뷰를 마치면서...
처음 github에 논문을 정리해 올리는거라 많이 부족하고 정확하지 않을 수 있습니다. 또한, 컴퓨터 사이언스와 중국어 부분은 정리하지 않았는데 일단 음성 인식 부분에 초점을 맞추고 싶어 그렇게 진행햐였습니다. 추후에 공부후에 추가하도록 하겠습니다! 부족한 정리 봐주셔서 감사합니다.
  
어떠한 피드백이나 조언, 질문등 모두 감사히 받겠습니다.  
fd873630@naver.com  
인하대학교 전자공학과 4학년 정지호  

