# Build context is the PROJECT ROOT (see retraining_stack.py), so this image can include
# training/train.py: one copy of the training code, shared by local training and retraining.
FROM public.ecr.aws/lambda/python:3.13

COPY lambda/retrain/requirements.txt ${LAMBDA_TASK_ROOT}/
RUN pip install --no-cache-dir -r ${LAMBDA_TASK_ROOT}/requirements.txt

COPY training/train.py ${LAMBDA_TASK_ROOT}/
COPY lambda/retrain/lambda_function.py ${LAMBDA_TASK_ROOT}/

CMD ["lambda_function.lambda_handler"]
