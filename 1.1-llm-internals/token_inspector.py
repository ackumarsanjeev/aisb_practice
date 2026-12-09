import argparse

from transformers import AutoTokenizer

DEFAULT_TOKENIZER = "Qwen/Qwen2.5-0.5B-Instruct"


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect text tokens and a model's chat template.")
    parser.add_argument("text", nargs="?", default="Summarize this note: the meeting starts at noon.")
    args = parser.parse_args()

    try:
        tokenizer = AutoTokenizer.from_pretrained(DEFAULT_TOKENIZER)
    except OSError as error:
        raise SystemExit(f"Could not load {DEFAULT_TOKENIZER}. The first run needs Hugging Face access.\n{error}") from None

    token_ids = tokenizer.encode(args.text, add_special_tokens=False)
    print(f"Tokenizer: {DEFAULT_TOKENIZER}")
    print(f"Input text: {args.text}")
    print(f"Token IDs: {token_ids}")
    print(f"Token pieces: {tokenizer.convert_ids_to_tokens(token_ids)}")
    print(f"Token count: {len(token_ids)}")

    messages = [
        {"role": "system", "content": "You are a concise assistant."},
        {"role": "user", "content": args.text},
    ]
    # The template adds role markers and starts a new assistant turn.
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    chat_ids = tokenizer.encode(rendered, add_special_tokens=False)
    print("\nRendered chat template:")
    print(rendered)
    print(f"Chat token IDs: {chat_ids}")
    print(f"Chat token count: {len(chat_ids)}")


if __name__ == "__main__":
    main()
