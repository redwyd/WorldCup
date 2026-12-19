import json
import time
import openai
import random
from tqdm import tqdm

def load_config_file(path: str) -> dict:
    """Load a JSON configuration file from the specified path and return it as a dictionary."""
    try:
        with open(path, 'r') as f:
            config_dict = json.load(f)
        return config_dict

    except FileNotFoundError:
        print(f"Error: The file '{path}' does not exist.")
        return None
    except json.JSONDecodeError as e:
        print(f"Error decoding JSON in '{path}': {e}")
        # Handle other potential JSON decoding errors here
        return None
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        # Handle other unexpected errors here
        return None

def sampling_json(origin_file, sample_file, num, seed) -> None:
    """Sample n instances from the specified dataset"""
    with open(origin_file, 'r') as f1, open(sample_file, 'w') as f2:
        random.seed(seed)
        lines = random.sample(f1.readlines(), num)
        print("Data Sampling ...")
        for line in tqdm(lines):
            line = json.loads(line)
            f2.write(json.dumps(line, ensure_ascii=False) + '\n')

def bitacc(res, accu, max_bit):
    res_bin = format(res, 'b').zfill(max_bit)
    accu_bin = format(accu, 'b').zfill(max_bit)
    acc_v = sum([res_bin[i] == accu_bin[i] for i in range(max_bit)])
    return acc_v

class OpenAIAPI(object):
    """API class for OpenAI API."""
    def __init__(self, model, temperature, system_content):
        """
            Initialize OpenAI API with model, temperature, and system content.

            Parameters:
                model (str): Model name for OpenAI API.
                temperature (float): Temperature value for OpenAI API.
                system_content (str): System content for OpenAI API.
        """

        self.model = model
        self.temperature = temperature
        self.system_content = system_content
        self.client = openai.OpenAI(
            base_url="xxx",
            api_key="xxx"
        )

    def get_result(self, query):
        """get result from OpenAI API."""
        while True:
            try:
                result = self.client.chat.completions.create(
                    model=self.model,
                    temperature=self.temperature,
                    messages=[
                        {"role": "system", "content": self.system_content},
                        {"role": "user", "content": query},
                    ]
                )
                break
            except Exception as e:
                print(f"OpenAI API error: {str(e)}")
            time.sleep(10)
        return result.choices[0].message.content