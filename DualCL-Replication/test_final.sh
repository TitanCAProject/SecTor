python main_test.py --method dualcl \
 --data_dir /raid/data/ivanairsan/Vulnerability-Detection/data/Combined/context0_commit/imbalance/msg+diff \
 --dataset Combined --model_name bert --test_batch_size 16 --model_path output/200225_Combined_multiencoder_msg_diff_imbalance_commit.pt \
 --test_data /raid/data/ivanairsan/Vulnerability-Detection/data/Git-random-commits/dualcl/random_commits_dec_60k.json
