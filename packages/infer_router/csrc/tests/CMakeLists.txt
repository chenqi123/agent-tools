add_executable(test_scorers test_scorers.cpp)
target_link_libraries(test_scorers PRIVATE infer_router)
target_include_directories(test_scorers PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../scorers
    ${CMAKE_CURRENT_SOURCE_DIR}/../prefix_cache
)
add_test(NAME test_scorers COMMAND test_scorers)

add_executable(test_kv_indexer test_kv_indexer.cpp)
target_link_libraries(test_kv_indexer PRIVATE infer_router)
target_include_directories(test_kv_indexer PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../scorers
    ${CMAKE_CURRENT_SOURCE_DIR}/../prefix_cache
)
add_test(NAME test_kv_indexer COMMAND test_kv_indexer)

add_executable(test_c_api test_c_api.cpp)
target_link_libraries(test_c_api PRIVATE infer_router_shared)
target_include_directories(test_c_api PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/..
)
add_test(NAME test_c_api COMMAND test_c_api)
