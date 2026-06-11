#!/bin/bash

SCENE=$1

for i in {1..1}; do
    
    # 运行训练命令
    python train.py -s "datadir/$SCENE" \
                   --model_path "datadir/$SCENE/output" \
                   -r 8 \
                   --seed 3 \
                   --pc_name merged \
                   --eval 

    EXIT_CODE=$?
    if [ $EXIT_CODE -eq 0 ]; then
        echo "✓ 第 $i 次运行成功完成"
    else
        echo "✗ 第 $i 次运行失败，退出代码: $EXIT_CODE"
        echo "终止脚本执行"
        exit $EXIT_CODE
    fi
    
   
    sleep 1
done

echo "========================================"
echo "完成!"