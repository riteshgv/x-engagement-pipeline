import os
from dotenv import load_dotenv
import tweepy
from groq import Groq
from transformers import pipeline as local_pipeline
from diffusers import StableDiffusionPipeline
import torch
from datetime import datetime

load_dotenv()

# Keys
TWITTER_API_KEY = os.getenv('TWITTER_API_KEY')
TWITTER_API_SECRET = os.getenv('TWITTER_API_SECRET')
TWITTER_ACCESS_TOKEN = os.getenv('TWITTER_ACCESS_TOKEN')
TWITTER_ACCESS_SECRET = os.getenv('TWITTER_ACCESS_SECRET')
TWITTER_BEARER_TOKEN = os.getenv('TWITTER_BEARER_TOKEN')
GROQ_API_KEY = os.getenv('GROQ_API_KEY')

# Clients
twitter_client = tweepy.Client(
    consumer_key=TWITTER_API_KEY,
    consumer_secret=TWITTER_API_SECRET,
    access_token=TWITTER_ACCESS_TOKEN,
    access_token_secret=TWITTER_ACCESS_SECRET,
    bearer_token=TWITTER_BEARER_TOKEN,
    wait_on_rate_limit=True
)

groq_client = Groq(api_key=GROQ_API_KEY)

# Local Models (text & image)
text_gen = None
img_gen = None

def load_local_models():
    global text_gen, img_gen
    try:
        text_gen = local_pipeline('text-generation', model='distilgpt2')
        print('✓ Local text model loaded')
    except Exception as e:
        print('Local text failed:', e)

    try:
        img_gen = StableDiffusionPipeline.from_pretrained(
            'runwayml/stable-diffusion-v1-5',
            torch_dtype=torch.float32,
            safety_checker=None,
            requires_safety_checker=False
        )
        img_gen.to('cpu')
        print('✓ Local image model loaded')
    except Exception as e:
        print('Local image failed:', e)

load_local_models()

def test_phase1():
    try:
        me = twitter_client.get_me()
        print(f'✓ Twitter: @{me.data.username}')
    except Exception as e:
        print('Twitter failed:', e)
        return

    try:
        resp = groq_client.chat.completions.create(
            messages=[{"role": "user", "content": "Say hi."}],
            model="llama-3.1-8b-instant",
            max_tokens=10
        )
        print(f'✓ Groq: {resp.choices[0].message.content.strip()}')
    except Exception as e:
        print('Groq failed:', e)
        return

    try:
        if text_gen:
            test = text_gen('Hi', max_length=10)[0]['generated_text']
            print(f'✓ Local HF Text: {test.strip()}')
        else:
            print('Local HF Text skipped')
    except Exception as e:
        print('Local HF Text failed:', e)
        return

    try:
        if img_gen:
            img = img_gen('test image', num_inference_steps=1, height=64, width=64).images[0]
            img.save('test_img.png')
            print('✓ Local HF Image: test_img.png created')
        else:
            print('Local HF Image skipped')
    except Exception as e:
        print('Local HF Image failed:', e)
        return

    print('PHASE 1 COMPLETE')

if __name__ == "__main__":
    test_phase1()