# AWS-provided Lambda base image: Python 3.13 + the Lambda runtime interface.
FROM public.ecr.aws/lambda/python:3.13

# Install dependencies first so Docker caches this layer when only code changes.
COPY requirements.txt ${LAMBDA_TASK_ROOT}/
RUN pip install --no-cache-dir -r ${LAMBDA_TASK_ROOT}/requirements.txt

COPY lambda_function.py ${LAMBDA_TASK_ROOT}/

CMD ["lambda_function.lambda_handler"]
