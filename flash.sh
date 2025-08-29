#!/bin/bash

# build/apps/$1 경로에서 빌드를 진행합니다.
make -C build/apps/$1/

# $2 변수의 값이 "y"인지 확인하는 조건문입니다.
# "y"인 경우 -a multi_dnn 명령어를 실행합니다.
if [ "$2" == "y" ]; then
    echo "Using flashtool without --nodata option because the second argument is 'y'."
    python3 scripts/flashtool.py -a $1
# $2 변수의 값이 "y"가 아닌 경우 -a multi_dnn --nodata 명령어를 실행합니다.
else
    echo "Using flashtool with --nodata option because the second argument is 'n'."
    python3 scripts/flashtool.py -a $1 --nodata
fi
