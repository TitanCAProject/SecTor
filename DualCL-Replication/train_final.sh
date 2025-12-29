python main.py --method dualcl \
 --data_dir ../data/Combined/context0_commit/imbalance/msg+diff \
 --dataset Combined --model_name bert --num_epoch 50 --early_stop 5 --train_batch_size 60 --test_batch_size 16 \
 --model_path output/200225_Combined_multiencoder_msg_diff_imbalance_commit.pt