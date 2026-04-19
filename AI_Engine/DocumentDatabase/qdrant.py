from qdrant_client import QdrantClient, models
from qdrant_client.models import PointStruct
from datetime import datetime, timedelta, timezone
import hashlib

class QDrantDatabase():
    def __init__(self, db_host, db_port):
        self.client = QdrantClient(url=db_host) 

    def create_collection(self, 
                        collection_name, 
                        dense_vector_size=None, 
                        exist_ok=True):
        if not self.check_client_connection():
            print(f"Connection to Qdrant service is corrupted. create_collection {collection_name} fail")
            return 

        dense_vector_name = "dense"
        # sparse_vector_name = "sparse"
        if not exist_ok:
            self.delete_collection(collection_name=collection_name)
        if not self.client.collection_exists(collection_name):
            print("QDRANT: Creating collection ", collection_name, " with vector size ", dense_vector_size)
            if dense_vector_size is not None: 
                self.client.create_collection(
                    collection_name=collection_name,
                    vectors_config={
                        dense_vector_name: models.VectorParams(
                            size=dense_vector_size, 
                            distance=models.Distance.COSINE
                        )
                    },  # size and distance are model dependent
                    # sparse_vectors_config={sparse_vector_name: models.SparseVectorParams()},
                )
            else: 
                self.client.create_collection(
                    collection_name=collection_name,
                )
            self.create_facet_index(collection_name)
    
    def check_client_connection(self):
        try:
            collections = self.client.get_collections()
            return True 
        except Exception as e:
            return False

    def delete_collection(self, collection_name):
        if not self.check_client_connection():
            print(f"Connection to Qdrant service is corrupted. Delete connection {collection_name} fail")
            return 
        if self.client.collection_exists(collection_name):
            self.client.delete_collection(collection_name=collection_name) 

    def delete_old_points(self, collection_name, overdate=5):
        now = datetime.now(timezone.utc)
        cutoff_time = now - timedelta(days=overdate)
        print(f"Removing points older than {cutoff_time.isoformat()}")
        filter_condition = models.Filter(
            must=[
                models.FieldCondition(
                    key="metadata.created_at",
                    range=models.Range(
                        lt=cutoff_time.isoformat()
                    )
                )
            ]
        )
        result = self.client.delete(
            collection_name=collection_name,
            points_selector=models.FilterSelector(
                filter=filter_condition
            )
        )
        print(f"Delete request sent: {result}")

    
    def create_facet_index(self, collection_name):
        self.client.create_payload_index(
            collection_name=collection_name,
            field_name="metadata.source",
            field_schema=models.PayloadSchemaType.KEYWORD
        )
        self.client.create_payload_index(
            collection_name=collection_name,
            field_name="metadata.doc_id",
            field_schema=models.PayloadSchemaType.KEYWORD
        )
        self.client.create_payload_index(
            collection_name=collection_name,
            field_name="metadata.session_id",
            field_schema=models.PayloadSchemaType.KEYWORD
        )

    def get_current_id(self, collection_name):
        count_result = self.client.count(
            collection_name=collection_name,
            exact=True
        ) 
        count = count_result.count
        return int(count)
    
    def get_max_id_point(self, collection_name):
        scroll_offset = None
        last_point = None
        max_id = 0
        while True:
            res = self.client.scroll(
                collection_name=collection_name,
                limit=1000000,
                offset=scroll_offset,
                with_payload=True,
                with_vectors=False
            )
            points, scroll_offset = res
            if points:
                last_point = points[-1]   
                if max_id < int(last_point.id):
                    max_id = int(last_point.id)

            if scroll_offset is None:
                break
        # max_point = points[-1]   
        # print("Max ID:", max_id)
        # print("Payload:", max_point.payload)
        return max_id

    def insert_question_answer(self, input_data, collection_name):
        if not self.check_client_connection():
            print(f"Connection to Qdrant service is corrupted. insert_to_collection {collection_name} fail")
            return 

        for data in input_data:
            # start_id = start_id + 1
            start_id = hashlib.md5(
                data["metadata"]["question"].encode()
            ).hexdigest()
            print("question_answer start_id ", start_id)
  
            test_result = []
            retry = 0
            while True:
                upsert_status = self.client.upsert(
                    collection_name=collection_name,
                    points=[
                        PointStruct(
                            id=start_id,
                            vector={
                                "dense": data["dense_vector"],
                            },
                            payload={"metadata": data["metadata"]}
                        )
                    ]
                )
                test_result = self.client.retrieve(
                    collection_name=collection_name,
                    ids=[start_id])
                if len(test_result):
                    print(f"Upsert {id} successfully")
                    break 
                else:
                    print(f"Upsert {id} fail. Retrying...")
                    retry += 1
                
                if retry >= 3:
                    break 


    def insert_to_collection(self, input_data, collection_name, image_mode=False):
        if not self.check_client_connection():
            print(f"Connection to Qdrant service is corrupted. insert_to_collection {collection_name} fail")
            return 

        # start_id = self.get_max_id_point(collection_name) 

        for data in input_data:
            # start_id = start_id + 1
            start_id = hashlib.md5(
                bytes(data["metadata"]["doc_id"]) + 
                bytes(data["metadata"]["chunk_id"]) + 
                data["metadata"]["chunk_content"].encode()
            ).hexdigest()
            print("start_id ", start_id)
            # print("======================================================")
            # print("text ", data["metadata"]["chunk_content"])
            # print("dense_vector ", data["dense_vector"])
            # print("sparse_indices ", data["sparse_indices"])
            # print("sparse_values ", data["sparse_values"])
            # print("======================================================")
            test_result = []
            retry = 0
            while True:
                upsert_status = self.client.upsert(
                    collection_name=collection_name,
                    points=[
                        PointStruct(
                            id=start_id,
                            vector={
                                "dense": data["dense_vector"],
                            },
                            payload={"metadata": data["metadata"]}
                        )
                    ]
                )
                test_result = self.client.retrieve(
                    collection_name=collection_name,
                    ids=[start_id])
                # print("test_retreive_upsert_result ", test_result)
                # print("upsert_status", upsert_status)
                if len(test_result):
                    print(f"Upsert {id} successfully")
                    break 
                else:
                    print(f"Upsert {id} fail. Retrying...")
                    retry += 1
                
                if retry >= 3:
                    break 
            
        