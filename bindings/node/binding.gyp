{
  "targets": [
    {
      "target_name": "gecko_node",
      "sources": ["gecko_napi.cpp"],
      "include_dirs": ["../../include"],
      "libraries": ["-L../../build", "-lgecko"],
      "cflags_cc": ["-std=c++20"]
    }
  ]
}
