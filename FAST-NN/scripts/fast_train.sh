for s in {0..49}
do
    for n in 128 256 512 1024 2048 4096 8192 16384 32768
    do
        echo $s $n
        python fast_train.py 
    done
done
