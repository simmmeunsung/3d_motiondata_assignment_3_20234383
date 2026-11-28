# Assignment 3: 3D Motion Data Post Processing

심은성 / 20234383

댄스 영상에서 3D 모션 데이터를 추출하고, 높이 보정 전후와 추가 스무딩 결과를 비교한 과제이다.

## 실행 환경

Python 3.11에서 실행했다. 필요한 라이브러리는 다음 명령어로 설치한다.

```bash
pip install -r requirements.txt
```

## 입력 영상과 실행 방법

사용한 영상의 출처: https://www.youtube.com/shorts/Ik1o8gNVgUw

원본 영상 파일은 저장소에 포함하지 않았다. 입력 영상을 `dance_video.mp4`로 준비한 뒤 아래 명령어를 실행한다. 다른 위치에 저장했다면 해당 영상의 경로를 지정한다.

```bash
python "3d_motiondata_assignment_3_심은성_20234383.py" "dance_video.mp4" --output results
```

코드는 하나의 Python 파일로 구성되어 있다. 실행하면 `results` 폴더에 좌표 데이터, CSV, 분석 JSON, 비교 그래프와 4분할 비교 영상을 저장한다. 분석 예시 프레임은 위 입력 영상에 맞춰 작성했다.

## 비교 영상

[웹페이지에서 바로 재생하기](https://simmmeunsung.github.io/3d_motiondata_assignment_3_20234383/)

[높이 보정 및 스무딩 전후 비교 영상 (MP4)](3d_motiondata_assignment_3_심은성_20234383_comparison.mp4)

왼쪽부터 원본 영상, 추출한 좌표, 높이 보정 결과, 추가 스무딩 결과를 같은 시간에 비교했다. 골격 영상은 3D 좌표를 정면에서 본 모습이다.
