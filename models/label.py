import serial
import serial.tools.list_ports

# 1. 레이블 파일 읽어서 리스트로 저장
try:
    with open('imagenet_labels.txt', 'r') as f:
        # 각 줄의 앞뒤 공백/개행문자를 제거하고 리스트로 만듭니다.
        labels = [line.strip() for line in f.readlines()]
    print(f"{len(labels)}개의 클래스 레이블을 로드했습니다.")
except FileNotFoundError:
    print("에러: 'imagenet_labels.txt' 파일을 찾을 수 없습니다.")
    print("레이블 파일을 스크립트와 같은 폴더에 저장해주세요.")
    exit()

# 사용 가능한 시리얼 포트 찾기 (선택 사항, 편의 기능)
ports = serial.tools.list_ports.comports()
coral_port = None
for port in ports:
    # Coral Dev Board Micro는 보통 'Serial' 또는 'USB SER' 같은 설명이 붙습니다.
    if 'Serial' in port.description or 'USB SER' in port.description:
        coral_port = port.device
        break

if not coral_port:
    print("Coral Dev Board Micro를 찾을 수 없습니다. 보드가 연결되어 있는지 확인하세요.")
    exit()

print(f"Coral Dev Board Micro를 {coral_port} 포트에서 찾았습니다.")

# 2. Coral Micro 보드와 시리얼 통신 연결
try:
    # 찾은 포트 이름으로 연결을 시도합니다.
    ser = serial.Serial(coral_port, 115200, timeout=1)
    print("시리얼 포트가 열렸습니다. 보드에서 데이터를 기다립니다...")

    while True:
        # 보드에서 한 줄씩 데이터 읽기 (UTF-8로 디코딩)
        line = ser.readline().decode('utf-8', errors='ignore').strip()
        
        # 원하는 데이터가 포함된 라인인지 확인
        if "Top prediction" in line:
            try:
                # "Task 1 ... Top prediction: 949 (score: 80)" 같은 라인 파싱
                parts = line.split()
                index = int(parts[5])
                score = int(parts[7].replace(')', ''))

                # 3. 인덱스를 클래스 이름으로 변환하여 출력
                # 인덱스가 레이블 리스트 범위 내에 있는지 확인
                if 0 <= index < len(labels):
                    class_name = labels[index]
                    print(f"✅ Prediction: '{class_name}' (Index: {index}, Score: {score})")
                else:
                    print(f"⚠️ 잘못된 인덱스 수신: {index}")

            except (IndexError, ValueError):
                # 가끔 데이터가 깨져서 들어올 경우를 대비한 예외 처리
                print(f"데이터 파싱 실패: {line}")

except serial.SerialException as e:
    print(f"시리얼 포트를 여는 중 에러 발생: {e}")
