# The scripts that other checks rely on.
find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND)
  if(APPLE)
    # same_code compares Mach-O arm64 objects via the Xcode toolchain.
    add_test(NAME tools.same_code COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/test_same_code.py")
  endif()
  add_test(NAME tools.captures COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/test_captures.py")
  add_test(NAME tools.pages COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/test_pages.py")
  if(Python3_VERSION VERSION_GREATER_EQUAL 3.11)
    add_test(NAME tools.training COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/test_training.py")
  endif()
endif()
