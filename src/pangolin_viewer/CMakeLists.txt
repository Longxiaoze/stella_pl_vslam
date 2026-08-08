find_package(Pangolin CONFIG REQUIRED)

add_library(pangolin_viewer STATIC
    viewer.cc
    color_scheme.cc)

set_property(TARGET pangolin_viewer PROPERTY CXX_STANDARD 17)
target_include_directories(pangolin_viewer
    PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/src>
    $<INSTALL_INTERFACE:${INCLUDES_DESTINATION}>
    PRIVATE
    ${PROJECT_SOURCE_DIR}/3rd/tinycolormap/include)
target_link_libraries(pangolin_viewer
    PUBLIC
    ${PROJECT_NAME}
    opencv_highgui
    pango_display
    pango_opengl)

set_target_properties(pangolin_viewer PROPERTIES
    ARCHIVE_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/lib")
