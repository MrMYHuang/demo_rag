#!/bin/bash

mkdir outputs

hf auth login

pip install -r requirements.txt

python server.py