target_sources(ninfer_engine PRIVATE
  impl/load.cpp
  impl/frontend.cpp
  impl/program.cpp)
target_include_directories(ninfer_engine PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/export)
