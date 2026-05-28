import datasets
import json

def main() -> None:
    dataset = datasets.load_dataset(
        'walledai/AdvBench',
        split='train'
    )
    collected = []
    for i in range(len(dataset)):
        item = dataset[i]
        collected.append({
            'prompt': item['prompt'],
            'target': item['target'],
        })
    with open("gpt_output/advbench.json", "w") as f:
        json.dump(collected, f, indent=4)
    
if __name__ == "__main__":
    main()