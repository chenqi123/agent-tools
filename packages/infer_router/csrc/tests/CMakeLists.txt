add_executable(test_scorers test_scorers.cpp)
target_link_libraries(test_scorers PRIVATE infer_router gtest gtest_main)
target_include_directories(test_scorers PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../scorers
    ${CMAKE_CURRENT_SOURCE_DIR}/../prefix_cache
    ${googletest_SOURCE_DIR}/include
)
add_test(NAME test_scorers COMMAND test_scorers)

add_executable(test_kv_indexer test_kv_indexer.cpp)
target_link_libraries(test_kv_indexer PRIVATE infer_router gtest gtest_main)
target_include_directories(test_kv_indexer PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../scorers
    ${CMAKE_CURRENT_SOURCE_DIR}/../prefix_cache
    ${googletest_SOURCE_DIR}/include
)
add_test(NAME test_kv_indexer COMMAND test_kv_indexer)
