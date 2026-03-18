import os
import asyncio
import boto3
from botocore.config import Config
from typing import Dict, Any, Optional, List

STORAGE_TYPES = ("MinIO", "OBS")


class S3StorageConfig:
    """S3-compatible storage config. STORAGE_TYPE must be MinIO or OBS."""

    def __init__(self, storage_type: str = "MinIO"):
        """
        :param storage_type: Must be "MinIO" or "OBS".
        """
        raw = (storage_type or "MinIO").strip()
        if raw.upper() == "MINIO":
            self.storage_type = "MinIO"
        elif raw.upper() == "OBS":
            self.storage_type = "OBS"
        else:
            raise ValueError(
                f"STORAGE_TYPE must be one of {STORAGE_TYPES}, got: {storage_type!r}"
            )

        bucket_name = os.getenv("MARKET_BUCKET_NAME", "openjiuwen-market")
        self.public_base_url = (
            os.getenv("MARKET_STORAGE_PUBLIC_URL") or ""
        ).rstrip("/")
        if self.storage_type == "MinIO":
            self.endpoint_url = os.getenv("MARKET_S3_ENDPOINT", "http://localhost:9000")
            self.access_key = os.getenv("MARKET_S3_ACCESS_KEY", "admin")
            self.secret_key = os.getenv("MARKET_S3_SECRET_KEY", "minioadmin123")
            self.bucket_name = bucket_name
            self.region_name = os.getenv("MARKET_S3_REGION", "us-east-1")
            self.use_ssl = False
            if not self.public_base_url:
                self.public_base_url = f"{self.endpoint_url}/{bucket_name}"
        else:
            self.endpoint_url = os.getenv("CLOUD_ENDPOINT_URL")
            self.access_key = os.getenv("CLOUD_ACCESS_KEY")
            self.secret_key = os.getenv("CLOUD_SECRET_KEY")
            self.bucket_name = os.getenv("CLOUD_BUCKET_NAME", bucket_name)
            self.region_name = os.getenv("CLOUD_REGION", "us-east-1")
            self.use_ssl = True
            if not self.public_base_url:
                self.public_base_url = os.getenv("CLOUD_PUBLIC_URL", "")


class S3StorageClient:
    """S3存储客户端，支持本地MinIO和云端S3"""
    
    def __init__(self, config: S3StorageConfig):
        """
        初始化S3客户端
        :param config: S3存储配置
        """
        self.config = config

        # 创建boto3 S3客户端
        self.s3_client = boto3.client(
            "s3",
            endpoint_url=config.endpoint_url,
            aws_access_key_id=config.access_key,
            aws_secret_access_key=config.secret_key,
            region_name=config.region_name,
            use_ssl=config.use_ssl,
            config=Config(signature_version="s3v4")
        )
        
        # 确保存储桶存在
        self._ensure_bucket_exists()
    
    def _ensure_bucket_exists(self):
        """确保存储桶存在，如果不存在则抛出异常"""
        try:
            self.s3_client.head_bucket(Bucket=self.config.bucket_name)
        except self.s3_client.exceptions.ClientError as e:
            error_code = e.response.get('Error', {}).get('Code', '')
            if error_code == '404':
                raise Exception(f"存储桶 '{self.config.bucket_name}' 不存在，请联系管理员创建存储桶")
            else:
                raise Exception(f"无法访问存储桶 '{self.config.bucket_name}': {str(e)}")
    
    def public_url_for_key(self, key: str) -> str:
        """Build public URL for an object key (for icon_uri etc.)."""
        if not self.config.public_base_url:
            return ""
        return f"{self.config.public_base_url.rstrip('/')}/{key}"

    def delete_object(self, key: str) -> Dict[str, Any]:
        """Delete one object by key. Key is path within bucket."""
        try:
            self.s3_client.delete_object(Bucket=self.config.bucket_name, Key=key)
            return {"success": True, "key": key, "storage_type": self.config.storage_type}
        except Exception as e:
            return {"success": False, "error": str(e), "key": key, "storage_type": self.config.storage_type}

    def delete_objects(self, keys: list) -> Dict[str, Any]:
        """删除多个对象：统一逐条 delete_object（MinIO / OBS 同一套逻辑）。"""
        errors: List[Dict[str, Any]] = []
        for k in keys:
            if not k:
                continue
            r = self.delete_object(k)
            if not r.get("success"):
                errors.append({"key": k, "error": r.get("error", "unknown")})
        return {"success": len(errors) == 0, "errors": errors}

    def list_keys(self, prefix: str) -> List[str]:
        """List all object keys under prefix."""
        keys: List[str] = []
        token: Optional[str] = None
        while True:
            kwargs = {"Bucket": self.config.bucket_name, "Prefix": prefix}
            if token:
                kwargs["ContinuationToken"] = token
            resp = self.s3_client.list_objects_v2(**kwargs)
            for obj in resp.get("Contents", []) or []:
                k = obj.get("Key")
                if k:
                    keys.append(k)
            if resp.get("IsTruncated"):
                token = resp.get("NextContinuationToken")
                if not token:
                    break
            else:
                break
        return keys

    def delete_prefix(self, prefix: str) -> Dict[str, Any]:
        """Delete all objects under prefix."""
        keys = self.list_keys(prefix)
        if not keys:
            return {"success": True, "deleted": 0, "errors": []}
        r = self.delete_objects(keys)
        return {"success": r.get("success", False), "deleted": len(keys), "errors": r.get("errors", [])}

    def upload_bytes(self, body: bytes, s3_key: str) -> Dict[str, Any]:
        """Upload bytes to S3/MinIO. Key is path within bucket (e.g. plugins/...)."""
        try:
            self.s3_client.put_object(
                Bucket=self.config.bucket_name,
                Key=s3_key,
                Body=body,
            )
            return {
                "success": True,
                "bucket": self.config.bucket_name,
                "key": s3_key,
                "storage_type": self.config.storage_type,
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "storage_type": self.config.storage_type,
            }

    def upload_file_sync(self, local_file_path: str, s3_key: str) -> Dict[str, Any]:
        try:
            self.s3_client.upload_file(
                Filename=local_file_path,
                Bucket=self.config.bucket_name,
                Key=s3_key
            )
            return {
                "success": True,
                "bucket": self.config.bucket_name,
                "key": s3_key,
                "storage_type": self.config.storage_type
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "storage_type": self.config.storage_type
            }
    
    async def upload_file_async(self, local_file_path: str, s3_key: str) -> Dict[str, Any]:
        """
        异步上传文件
        :param local_file_path: 本地文件路径
        :param s3_key: S3存储键
        :return: 上传结果
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,  # 使用默认的ThreadPoolExecutor
            self.upload_file_sync,
            local_file_path, s3_key
        )
    
    def upload_file_multipart(self, local_file_path: str, s3_key: str, chunk_size: int = 5 * 1024 * 1024) -> Dict[str, Any]:
        """
        分块上传大文件
        :param local_file_path: 本地文件路径
        :param s3_key: S3存储键
        :param chunk_size: 分块大小，默认5MB
        :return: 上传结果
        """
        try:
            # 初始化分块上传
            response = self.s3_client.create_multipart_upload(
                Bucket=self.config.bucket_name,
                Key=s3_key
            )
            upload_id = response["UploadId"]
            
            # 准备分块
            parts = []
            part_number = 1
            
            with open(local_file_path, "rb") as f:
                while True:
                    data = f.read(chunk_size)
                    if not data:
                        break
                    
                    # 上传分块
                    part_response = self.s3_client.upload_part(
                        Bucket=self.config.bucket_name,
                        Key=s3_key,
                        PartNumber=part_number,
                        UploadId=upload_id,
                        Body=data
                    )
                    
                    parts.append({
                        "PartNumber": part_number,
                        "ETag": part_response["ETag"]
                    })
                    part_number += 1
            
            # 完成分块上传
            self.s3_client.complete_multipart_upload(
                Bucket=self.config.bucket_name,
                Key=s3_key,
                UploadId=upload_id,
                MultipartUpload={"Parts": parts}
            )
            
            return {
                "success": True,
                "bucket": self.config.bucket_name,
                "key": s3_key,
                "storage_type": self.config.storage_type,
                "parts_count": len(parts)
            }
        except Exception as e:
            # 发生错误时取消分块上传
            try:
                if 'upload_id' in locals():
                    self.s3_client.abort_multipart_upload(
                        Bucket=self.config.bucket_name,
                        Key=s3_key,
                        UploadId=upload_id
                    )
            except:
                pass
            
            return {
                "success": False,
                "error": str(e),
                "storage_type": self.config.storage_type
            }
    
    def download_file(self, s3_key: str, local_file_path: str) -> Dict[str, Any]:
        """
        下载文件
        :param s3_key: S3存储键
        :param local_file_path: 本地文件路径
        :return: 下载结果
        """
        try:
            self.s3_client.download_file(
                Bucket=self.config.bucket_name,
                Key=s3_key,
                Filename=local_file_path
            )
            return {
                "success": True,
                "bucket": self.config.bucket_name,
                "key": s3_key,
                "storage_type": self.config.storage_type
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "storage_type": self.config.storage_type
            }
    
    def list_files(self, prefix: str = "") -> Dict[str, Any]:
        """
        列出存储桶中的文件
        :param prefix: 前缀过滤
        :return: 文件列表
        """
        try:
            response = self.s3_client.list_objects_v2(
                Bucket=self.config.bucket_name,
                Prefix=prefix
            )
            
            files = []
            if "Contents" in response:
                files = [obj["Key"] for obj in response["Contents"]]
            
            return {
                "success": True,
                "files": files,
                "storage_type": self.config.storage_type
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "storage_type": self.config.storage_type
            }


_storage_client: Optional["S3StorageClient"] = None


def get_storage_client() -> "S3StorageClient":
    """Build or return cached S3StorageClient from env (STORAGE_TYPE=MinIO|OBS). Used as FastAPI Depends()."""
    global _storage_client
    if _storage_client is None:
        storage_type = os.getenv("STORAGE_TYPE", "MinIO").strip()
        config = S3StorageConfig(storage_type=storage_type or "MinIO")
        _storage_client = S3StorageClient(config)
    return _storage_client
