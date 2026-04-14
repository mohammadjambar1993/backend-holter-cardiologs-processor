IMAGE_NAME=holter-processor
ECR_URL=793672161147.dkr.ecr.us-east-2.amazonaws.com

all: build

build:
	docker build --platform linux/arm64 --build-arg PYPI_USERNAME=$(PYPI_USERNAME) --build-arg PYPI_PASSWORD=$(PYPI_PASSWORD) -t $(IMAGE_NAME) .

clean:
	docker rmi $(IMAGE_NAME)

tag_and_push:
	docker tag $(IMAGE_NAME):latest $(ECR_URL)/$(IMAGE_NAME):latest
	docker push $(ECR_URL)/$(IMAGE_NAME):latest

.PHONY: all build clean tag_and_push
