# -*- coding: utf-8 -*-
import time
from nebula3.gclient.net import ConnectionPool
from nebula3.Config import Config
from nebula_config import NEBULA_HOST, NEBULA_PORT, NEBULA_USER, NEBULA_PASSWORD

SPACE_NAME = "test"

def main():
    config = Config()
    config.max_connection_pool_size = 10
    pool = ConnectionPool()
    
    print(f"Connecting to NebulaGraph at {NEBULA_HOST}:{NEBULA_PORT}...")
    if not pool.init([(NEBULA_HOST, NEBULA_PORT)], config):
        print("Failed to initialize connection pool")
        return

    session = pool.get_session(NEBULA_USER, NEBULA_PASSWORD)
    
    try:
        print(f"Dropping space '{SPACE_NAME}' if exists...")
        resp = session.execute(f"DROP SPACE IF EXISTS {SPACE_NAME}")
        if not resp.is_succeeded():
            print(f"Drop space failed: {resp.error_msg()}")
            
        # 等待 Space 删除完成（Nebula 异步操作）
        time.sleep(5)
        
        print(f"Creating space '{SPACE_NAME}'...")
        # 注意：VID TYPE 使用 FIXED_STRING(32) 存储 MD5 (兼容之前的脚本)
        # 也可以考虑使用 INT64 或更长的 STRING
        create_space_ngql = f"CREATE SPACE IF NOT EXISTS {SPACE_NAME}(partition_num=10, replica_factor=1, vid_type=FIXED_STRING(64));"
        resp = session.execute(create_space_ngql)
        if not resp.is_succeeded():
            print(f"Create space failed: {resp.error_msg()}")
            return
        
        print("Space created. Waiting 10s for heartbeat synchronization...")
        time.sleep(10)
        print("Space reset complete.")
        
    except Exception as e:
        print(f"Error: {e}")
    finally:
        session.release()
        pool.close()

if __name__ == "__main__":
    main()
