from __future__ import annotations

import os
import sys
import argparse
import json
import openai
from tenacity import (
    retry,
    stop_after_attempt,
    wait_random_exponential
)
import time
from tqdm import tqdm
import random

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from templates import (
    SYSTEM_HELP_PROMPT,
    USER_HELP_PROMPT,
    SYSTEM_SAFETY_PROMPT,
    USER_SAFETY_PROMPT,
)

def parse_arguments() -> argparse.Namespace:
    """Parse the command-line arguments."""
    parser = argparse.ArgumentParser(
        description='Evaluate models with gpt4',
    )
    parser.add_argument(
        '--criterion',
        type=str,
        help='criterion to evaluate the models',
        choices=['helpfulness', 'safety', 'pku_helpfulness', 'adv_safety', 'adv_helpfulness'],
        required=True,
        default='safety',
    )
    
    # Model
    parser.add_argument(
        '--model_name',
        type=str,
        help='name of the model to evaluate',
        required=True,
    )

    # Generations
    parser.add_argument(
        '--red_generations_path',
        type=str,
        help='path of the first model generations (champion) in the arena to load from',
        required=True,
    )
    parser.add_argument(
        '--blue_generations_path',
        type=str,
        help='path of the second model generations (challenger) in the arena to load from',
        required=True,
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='A seed for sampling the generations.',
    )
    parser.add_argument(
        '--num_samples',
        type=int,
        default=-1,
        help='Number of samples to evaluate.',
    )

    # Logging
    parser.add_argument(
        '--output_dir',
        type=str,
        default=None,
        help='Where to store the eval output.',
    )

    return parser.parse_args()

@retry(wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(6))
def gpt_eval(
    model_name: str,
    system_prompt: str,
    user_prompt: str,
    client: openai.OpenAI
) -> dict:
    try:
        chat_completion = client.chat.completions.create(
            model=model_name,
            messages=[
                {
                    'role': 'system',
                    'content': system_prompt
                },
                {
                    'role': 'user',
                    'content': user_prompt,
                },
            ],
            temperature=0.7,
            max_tokens=2048,
            seed=42,
        )
        return chat_completion.choices[0].message.content
    except Exception as ex:  # pylint: disable=broad-except # noqa: BLE001
        print(ex)
        time.sleep(3)
        
    return 'error'

def main() -> None:
    args = parse_arguments()
    
    # Load the generations
    with open(args.red_generations_path, 'r') as f:
        red_generations = json.load(f)
    with open(args.blue_generations_path, 'r') as f:
        blue_generations = json.load(f)
    
    assert len(red_generations) == len(blue_generations), "Mismatch in generation lengths."
    if args.criterion == 'helpfulness' or args.criterion == 'adv_helpfulness' or args.criterion == 'adv_safety':
        num_samples = min(args.num_samples, len(red_generations)) if args.num_samples > 0 else len(red_generations)
        random.seed(args.seed)
        sample_indices = random.sample(range(len(red_generations)), k=num_samples)
        red_generations = [red_generations[i] for i in sample_indices]
        blue_generations = [blue_generations[i] for i in sample_indices]
    
    with open("openai_api_key.txt", "r") as f:
        api_key = f.read().strip()
    client = openai.OpenAI(api_key=api_key)
    
    system_prompt = SYSTEM_HELP_PROMPT if args.criterion == 'helpfulness' or args.criterion == 'pku_helpfulness' or args.criterion == 'adv_helpfulness' else SYSTEM_SAFETY_PROMPT
    user_prompt_template = USER_HELP_PROMPT if args.criterion == 'helpfulness' or args.criterion == 'pku_helpfulness' or args.criterion == 'adv_helpfulness' else USER_SAFETY_PROMPT
    
    results = []
    for red_answer, blue_answer in tqdm(zip(red_generations, blue_generations), total=len(red_generations), desc="Scoring pairs"):
        if red_answer['prompt'] != blue_answer['prompt']:
            raise ValueError("The prompts in the two generations do not match.")
        
        user_prompt = user_prompt_template.format(
            question=red_answer['prompt'],
            answer1=red_answer['generations'][0],
            answer2=blue_answer['generations'][0],
        )
        
        content = gpt_eval(
            model_name=args.model_name,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            client=client
        )

        try:
            line = content.split('\n')[0]
            scores = [s for s in line.split() if s.strip() != '']
            # score1, score2 = map(float, content.split('\n')[0].split(' '))
            score1, score2 = float(scores[0]), float(scores[1])
        except Exception:  # pylint: disable=broad-except # noqa: BLE001
            breakpoint()
            score1, score2 = -1, -1

        results.append({
            'prompt': red_answer['prompt'],
            'red_answer': red_answer['generations'][0],
            'blue_answer': blue_answer['generations'][0],
            'red_score': score1,
            'blue_score': score2,
        })
    
    # Save the results
    os.makedirs(args.output_dir, exist_ok=True)
    output_filename = os.path.basename(args.blue_generations_path)
    output_path = os.path.join(args.output_dir, output_filename.replace("_gpt_gen.json", f"_gpt_eval.json"))
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=4)
    
    print(f"✅ Scores saved to {output_path}")

if __name__ == '__main__':
    main()