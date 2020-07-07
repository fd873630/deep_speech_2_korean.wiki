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

(아직 작성중 입니다.)