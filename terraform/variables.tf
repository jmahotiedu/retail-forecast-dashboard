variable "aws_region" {
  description = "AWS region for all resources"
  type        = string
  default     = "us-east-1"
}

variable "environment" {
  description = "Deployment environment (dev, staging, prod)"
  type        = string
  default     = "dev"
}

variable "project_name" {
  description = "Project name used for resource naming"
  type        = string
  default     = "retail-forecast"
}

variable "raw_bucket_name" {
  description = "S3 bucket name for raw data"
  type        = string
  default     = "retail-raw"
}

variable "processed_bucket_name" {
  description = "S3 bucket name for processed data"
  type        = string
  default     = "retail-processed"
}

variable "models_bucket_name" {
  description = "S3 bucket name for model artifacts"
  type        = string
  default     = "retail-models"
}

variable "container_cpu" {
  description = "Fargate task CPU units (1024 = 1 vCPU)"
  type        = number
  default     = 256
}

variable "container_memory" {
  description = "Fargate task memory in MiB"
  type        = number
  default     = 512
}

variable "desired_count" {
  description = "Number of ECS tasks to run"
  type        = number
  default     = 1
}
