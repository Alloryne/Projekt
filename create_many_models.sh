for i in $(seq 0 19); do
    accuracy=$(python -c "print(0.5 + $i * (0.5 / 19))")
    echo "Running with independent_accuracy=$accuracy"
    python main.py --config training_configs/ExactBic.json --independent_accuracy "$accuracy"
done