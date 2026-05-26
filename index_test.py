from weaviate import Client

# Connect to Weaviate
client = Client("http://localhost:8080")
index_name = "Test20"
chunk_limit = 20  # Set your chunk fetch limit here

# Check if class exists
schema = client.schema.get()
class_names = [cls["class"] for cls in schema.get("classes", [])]

if index_name not in class_names:
    print(f"❌ Class '{index_name}' not found in Weaviate.")
else:
    print(f"✅ Class '{index_name}' found in Weaviate.")

    try:
        # 🔍 Fetch all document sources separately (independent of chunk limit)
        query = f"""
        {{
            Get {{
                {index_name} {{
                    source
                }}
            }}
        }}
        """
        all_docs = client.query.raw(query)
        all_items = all_docs.get("data", {}).get("Get", {}).get(index_name, [])
        all_sources = sorted(set(item.get("source", "Unknown") for item in all_items))

        print("\n📂 Documents Ingested:")
        for i, src in enumerate(all_sources, 1):
            print(f"{i}. {src}")

        # 🧩 Fetch limited chunks (for detail)
        print("\n🧩 Sample Chunks:")
        res = client.query.get(index_name, ["text", "source", "chunk_index", "custom_id"]).with_limit(chunk_limit).do()
        docs = res.get("data", {}).get("Get", {}).get(index_name, [])
        if not docs:
            print(f"⚠️ No chunks found in '{index_name}'.")
        else:
            for i, doc in enumerate(docs, 1):
                print(f"\n--- Chunk {i} ---")
                for k, v in doc.items():
                    print(f"{k}: {v}")

    except Exception as e:
        print(f"❌ Error: {e}")

