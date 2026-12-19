import torch
import random
from utils.utils import OpenAIAPI
from nltk.corpus import wordnet
from nltk.tokenize import sent_tokenize
from transformers import T5Tokenizer, T5ForConditionalGeneration, BertTokenizer, BertForMaskedLM, AutoTokenizer


class WordDeletion(object):
    """Delete words randomly from the text."""

    def __init__(self, ratio: float) -> None:
        """
            Initialize the word deletion editor.

            Parameters:
                ratio (float): The ratio of words to delete.
        """
        self.ratio = ratio

    def attack(self, text: str, reference=None):
        """Delete words randomly from the text."""

        # Handle empty string input
        if not text:  
            return text

        random.seed(0)
        # Split the text into words and randomly delete each word based on the ratio
        word_list = text.split()
        edited_words = [word for word in word_list if random.random() >= self.ratio]

        # Join the words back into a single string
        deleted_text = ' '.join(edited_words)

        return deleted_text

class SynonymSubstitution(object):
    """Randomly replace words with synonyms from WordNet."""

    def __init__(self, ratio: float) -> None:
        """
            Initialize the synonym substitution editor.

            Parameters:
                ratio (float): The ratio of words to replace.
        """
        self.ratio = ratio
        # Ensure wordnet data is available
        # nltk.download('wordnet')

    def attack(self, text: str, reference=None):
        """Randomly replace words with synonyms from WordNet."""
        words = text.split()
        num_words = len(words)
        
        # Dictionary to cache synonyms for words
        word_synonyms = {}

        random.seed(21)

        # First pass: Identify replaceable words and cache their synonyms
        replaceable_indices = []
        for i, word in enumerate(words):
            if word not in word_synonyms:
                synonyms = [syn for syn in wordnet.synsets(word) if len(syn.lemmas()) > 1]
                word_synonyms[word] = synonyms
            if word_synonyms[word]:
                replaceable_indices.append(i)

        # Calculate the number of words to replace
        num_to_replace = min(int(self.ratio * num_words), len(replaceable_indices))

        # Randomly select words to replace
        if num_to_replace > 0:
            indices_to_replace = random.sample(replaceable_indices, num_to_replace)
        
            # Perform replacement
            for i in indices_to_replace:
                synonyms = word_synonyms[words[i]]
                chosen_syn = random.choice(synonyms)
                new_word = random.choice(chosen_syn.lemmas()[1:]).name().replace('_', ' ')
                words[i] = new_word

        # Join the words back into a single string
        replaced_text = ' '.join(words)

        return replaced_text

class ContextAwareSynonymSubstitution(object):
    """Randomly replace words with synonyms from WordNet based on the context."""

    def __init__(self, ratio: float, tokenizer: BertTokenizer, model: BertForMaskedLM, device='cuda') -> None:
        """
        Initialize the context-aware synonym substitution editor.

        Parameters:
            ratio (float): The ratio of words to replace.
            tokenizer (BertTokenizer): Tokenizer for BERT model.
            model (BertForMaskedLM): BERT model for masked language modeling.
            device (str): Device to run the model (e.g., 'cuda', 'cpu').
        """
        self.ratio = ratio
        self.tokenizer = tokenizer
        self.model = model
        self.device = device
        # nltk.download('wordnet')
    
    def _get_synonyms_from_wordnet(self, word: str):
        """ Return a list of synonyms for the given word using WordNet. """
        synonyms = set()
        for syn in wordnet.synsets(word):
            for lemma in syn.lemmas():
                synonyms.add(lemma.name().replace('_', ' '))
        return list(synonyms)

    def attack(self, text: str, reference=None):
        """Randomly replace words with synonyms from WordNet based on the context."""
        words = text.split()
        num_words = len(words)
        replaceable_indices = []

        random.seed(77)
        for i, word in enumerate(words):
            if self._get_synonyms_from_wordnet(word):
                replaceable_indices.append(i)

        num_to_replace = int(min(self.ratio, len(replaceable_indices) / num_words) * num_words)
        indices_to_replace = random.sample(replaceable_indices, num_to_replace)

        real_replace = 0

        for i in indices_to_replace:
            # Create a sentence with a [MASK] token
            masked_sentence = words[:i] + ['[MASK]'] + words[i+1:]
            masked_text = " ".join(masked_sentence)
            
            # Use BERT to predict the token for [MASK]
            inputs = self.tokenizer(masked_text, return_tensors='pt', padding=True, truncation=True).to(self.device)
            mask_position = torch.where(inputs["input_ids"][0] == self.tokenizer.mask_token_id)[0].item()

            with torch.no_grad():
                outputs = self.model(**inputs)

            predictions = outputs.logits[0, mask_position]
            predicted_indices = torch.argsort(predictions, descending=True)
            predicted_tokens = self.tokenizer.convert_ids_to_tokens(predicted_indices[0:1])
            words[i] = predicted_tokens[0]
            real_replace += 1
        
        replaced_text = ' '.join(words)

        return replaced_text

class GPTParaphraser(object):
    """Paraphrase a text using the GPT model."""

    def __init__(self, openai_model: str, prompt: str) -> None:
        """
            Initialize the GPT paraphraser.

            Parameters:
                openai_model (str): The OpenAI model to use for paraphrasing.
                prompt (str): The prompt to use for paraphrasing.
        """
        self.openai_model = openai_model
        self.prompt = prompt

    def attack(self, text: str, reference=None):
        """Paraphrase the text using the GPT model."""
        openai_util = OpenAIAPI(model=self.openai_model, temperature=0.7, system_content="Your are a helpful assistant to rewrite the text.")
        paraphrased_text = openai_util.get_result(self.prompt + text)
        return paraphrased_text

class BackTranslation(object):
    """Translate text from source language to intermediary language, then back to the source language."""

    def __init__(self, device, from_lang='en', to_lang='zh') -> None:
        """
        Initialize the back translation editor.

        Parameters:
            translate_to_intermediary (function): The function to translate text to the intermediary language.
            translate_to_source (function): The function to translate text to the source language.
        """
        super().__init__()
        self.device = device
        self.model = T5ForConditionalGeneration.from_pretrained('xxx/model/t5_translate_en_ru_zh_small_1024').to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained('xxx/model/t5_translate_en_ru_zh_small_1024')
        self.prefix1 = 'translate to zh'
        self.prefix2 = 'translate to en'

    def attack(self, text: str, reference=None, is_watermarked=True):
        intermediary_input_ids = self.tokenizer(self.prefix1 + text, return_tensors='pt')['input_ids'].to(self.device)
        intermediary_tokens = self.model.generate(intermediary_input_ids)
        intermediary_result = self.tokenizer.batch_decode(intermediary_tokens, skip_special_tokens=True)

        edit_input_ids = self.tokenizer(self.prefix2 + intermediary_result[0], return_tensors='pt')['input_ids'].to(self.device)
        edit_tokens = self.model.generate(edit_input_ids)
        edit_result = self.tokenizer.batch_decode(edit_tokens, skip_special_tokens=True)
        return edit_result

class DipperParaphraser(object):
    """Paraphrase a text using the DIPPER model."""

    def __init__(self, tokenizer: T5Tokenizer, model: T5ForConditionalGeneration, device='cuda',
                 lex_diversity: int = 60, order_diversity: int = 0, sent_interval: int = 1, **kwargs):
        """
            Paraphrase a text using the DIPPER model.

            Parameters:
                tokenizer (T5Tokenizer): The tokenizer for the DIPPER model.
                model (T5ForConditionalGeneration): The DIPPER model.
                device (str): The device to use for inference.
                lex_diversity (int): The lexical diversity of the output, choose multiples of 20 from 0 to 100. 0 means no diversity, 100 means maximum diversity.
                order_diversity (int): The order diversity of the output, choose multiples of 20 from 0 to 100. 0 means no diversity, 100 means maximum diversity.
                sent_interval (int): The number of sentences to process at a time.
        """
        self.tokenizer = tokenizer
        self.model = model.eval()
        self.device = device
        self.lex_diversity = lex_diversity
        self.order_diversity = order_diversity
        self.sent_interval = sent_interval
        self.gen_kwargs = {}
        self.gen_kwargs.update(kwargs)

        # Validate diversity settings
        self._validate_diversity(self.lex_diversity, "Lexical")
        self._validate_diversity(self.order_diversity, "Order")
    
    def _validate_diversity(self, value: int, type_name: str):
        """Validate the diversity value."""
        assert value in [0, 20, 40, 60, 80, 100]

    def attack(self, text: str, reference=None):
        """Edit the text using the DIPPER model."""

        # Calculate the lexical and order diversity codes
        lex_code = int(100 - self.lex_diversity)
        order_code = int(100 - self.order_diversity)
        
        # Preprocess the input text
        text = " ".join(text.split())
        sentences = sent_tokenize(text)
        
        # Preprocess the reference text
        prefix = " ".join(reference.replace("\n", " ").split())
        
        output_text = ""
        
        # Process the input text in sentence windows
        for sent_idx in range(0, len(sentences), self.sent_interval):
            curr_sent_window = " ".join(sentences[sent_idx:sent_idx + self.sent_interval])
            
            # Prepare the input for the model
            final_input_text = f"lexical = {lex_code}, order = {order_code}"
            if prefix:
                final_input_text += f" {prefix}"
            final_input_text += f" <sent> {curr_sent_window} </sent>"
            
            # Tokenize the input
            final_input = self.tokenizer([final_input_text], return_tensors="pt")
            final_input = {k: v.cuda() for k, v in final_input.items()}
            
            # Generate the edited text
            with torch.inference_mode():
                outputs = self.model.generate(**final_input, **self.gen_kwargs)
            outputs = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
            
            # Update the prefix and output text
            prefix += " " + outputs[0]
            output_text += " " + outputs[0]

        return output_text

class CopyPaste(object):
    """Copy watermarked text and paste it in unwatermarked text."""

    def __init__(self, args, tokenizer, cp_attack_type='single-single', cp_attack_insertion_len="20", cp_attack_num_insertions=3) -> None:
        self.args = args
        self.tokenizer = tokenizer
        self.cp_attack_type = cp_attack_type
        self.cp_attack_insertion_len = cp_attack_insertion_len
        self.cp_attack_num_insertions = cp_attack_num_insertions

        if "%" in self.cp_attack_insertion_len:
            self.cp_attack_insertion_len = (int((int(self.cp_attack_insertion_len[:-1]) / 100) * self.args.max_new_tokens) // self.cp_attack_num_insertions)
        else:
            self.cp_attack_insertion_len = int(self.cp_attack_insertion_len)

    def attack(self, watermarked_text, unwatermarked_text, reference=None, is_watermarked=True):
        tokenized_dst = self.tokenizer(watermarked_text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
        tokenized_src = self.tokenizer(unwatermarked_text,return_tensors="pt", add_special_tokens=False)["input_ids"][0]
        min_token_count = min(len(tokenized_dst), len(tokenized_src))

        if min_token_count < self.args.max_new_tokens / self.cp_attack_num_insertions:
            return watermarked_text

        if self.cp_attack_type == "single-single":  # 1-t
            tokenized_attacked_output = self.single_insertion(
                self.cp_attack_insertion_len,
                min_token_count,
                tokenized_dst,
                tokenized_src,
            )
        elif self.cp_attack_type == "triple-single":  # 3-t
            tokenized_attacked_output = self.triple_insertion_single_len(
                self.cp_attack_insertion_len,
                min_token_count,
                tokenized_dst,
                tokenized_src,
            )
        elif self.cp_attack_type == "k-t":
            tokenized_attacked_output = self.k_insertion_t_len(
                self.cp_attack_num_insertions,  # k
                self.cp_attack_insertion_len,  # t
                min_token_count,
                tokenized_dst,
                tokenized_src,
            )
        else:
            raise ValueError(f"Invalid attack type: {self.cp_attack_type}")

        return self.tokenizer.batch_decode([tokenized_attacked_output], skip_special_tokens=True)[0]

    def single_insertion(
        self,
        attack_len,
        min_token_count,
        tokenized_no_wm_output,  # dst
        tokenized_w_wm_output,  # src
    ):
        top_insert_loc = min_token_count - attack_len
        rand_insert_locs = torch.randint(low=0, high=top_insert_loc, size=(2,))

        # tokenized_no_wm_output_cloned = torch.clone(tokenized_no_wm_output) # used to be tensor
        tokenized_no_wm_output_cloned = torch.tensor(tokenized_no_wm_output)
        tokenized_w_wm_output = torch.tensor(tokenized_w_wm_output)

        tokenized_no_wm_output_cloned[
            rand_insert_locs[0].item() : rand_insert_locs[0].item() + attack_len
        ] = tokenized_w_wm_output[rand_insert_locs[1].item() : rand_insert_locs[1].item() + attack_len]

        return tokenized_no_wm_output_cloned


    def triple_insertion_single_len(
        self,
        attack_len,
        min_token_count,
        tokenized_no_wm_output,  # dst
        tokenized_w_wm_output,  # src
    ):
        tmp_attack_lens = (attack_len, attack_len, attack_len)

        random.seed(0)
        while True:
            rand_insert_locs = torch.randint(low=0, high=min_token_count, size=(len(tmp_attack_lens),))
            _, indices = torch.sort(rand_insert_locs)

            if (
                rand_insert_locs[indices[0]] + attack_len <= rand_insert_locs[indices[1]]
                and rand_insert_locs[indices[1]] + attack_len <= rand_insert_locs[indices[2]]
                and rand_insert_locs[indices[2]] + attack_len <= min_token_count
            ):
                break

        # replace watermarked sections into unwatermarked ones
        # tokenized_no_wm_output_cloned = torch.clone(tokenized_no_wm_output) # used to be tensor
        tokenized_no_wm_output_cloned = torch.tensor(tokenized_no_wm_output)
        tokenized_w_wm_output = torch.tensor(tokenized_w_wm_output)

        for i in range(len(tmp_attack_lens)):
            start_idx = rand_insert_locs[indices[i]]
            end_idx = rand_insert_locs[indices[i]] + attack_len

            tokenized_no_wm_output_cloned[start_idx:end_idx] = tokenized_w_wm_output[start_idx:end_idx]

        return tokenized_no_wm_output_cloned


    def k_insertion_t_len(
        self,
        num_insertions,
        insertion_len,
        min_token_count,
        tokenized_dst_output,  # dst
        tokenized_src_output,  # src
        verbose=False,
    ):
        insertion_lengths = [insertion_len] * num_insertions

        # these aren't save to rely on indiv, need to use the min of both
        # dst_length = len(tokenized_dst_output)
        # src_length = len(tokenized_src_output) # not needed, on account of considering only min_token_count
        # as the max allowed index

        while True:
            rand_insert_locs = torch.randint(
                low=0, high=min_token_count, size=(len(insertion_lengths),)
            )
            _, indices = torch.sort(rand_insert_locs)

            if verbose:
                print(f"indices: {[rand_insert_locs[indices[i]] for i in range(len(insertion_lengths))]}")
                print(f"gaps: {[rand_insert_locs[indices[i + 1]] - rand_insert_locs[indices[i]] for i in range(len(insertion_lengths) - 1)] + [min_token_count - rand_insert_locs[indices[-1]]]}")

            # check for overlap condition for all insertions
            overlap = False
            for i in range(len(insertion_lengths) - 1):
                if (
                    rand_insert_locs[indices[i]] + insertion_lengths[indices[i]]
                    > rand_insert_locs[indices[i + 1]]
                ):
                    overlap = True
                    break

            if (
                not overlap
                and rand_insert_locs[indices[-1]] + insertion_lengths[indices[-1]] < min_token_count
            ):
                break

        # replace watermarked sections into unwatermarked ones

        tokenized_dst_output_cloned = torch.tensor(tokenized_dst_output)
        tokenized_src_output = torch.tensor(tokenized_src_output)

        for i in range(len(insertion_lengths)):
            start_idx = rand_insert_locs[indices[i]]
            end_idx = rand_insert_locs[indices[i]] + insertion_lengths[indices[i]]

            tokenized_dst_output_cloned[start_idx:end_idx] = tokenized_src_output[start_idx:end_idx]

        return tokenized_dst_output_cloned