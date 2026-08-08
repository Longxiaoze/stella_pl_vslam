# Add sources
target_sources(${PROJECT_NAME}
               PRIVATE
               ${CMAKE_CURRENT_SOURCE_DIR}/global_bundle_adjuster.h
               ${CMAKE_CURRENT_SOURCE_DIR}/global_bundle_adjuster.cc
               ${CMAKE_CURRENT_SOURCE_DIR}/graph_optimizer.h
               ${CMAKE_CURRENT_SOURCE_DIR}/graph_optimizer.cc
               ${CMAKE_CURRENT_SOURCE_DIR}/local_bundle_adjuster_factory.h
               ${CMAKE_CURRENT_SOURCE_DIR}/local_bundle_adjuster_g2o.h
               ${CMAKE_CURRENT_SOURCE_DIR}/local_bundle_adjuster_g2o.cc
               "$<$<BOOL:${USE_GTSAM}>:${CMAKE_CURRENT_SOURCE_DIR}/local_bundle_adjuster_gtsam.h>"
               "$<$<BOOL:${USE_GTSAM}>:${CMAKE_CURRENT_SOURCE_DIR}/local_bundle_adjuster_gtsam.cc>"
               ${CMAKE_CURRENT_SOURCE_DIR}/local_bundle_adjuster.h
               #        ${CMAKE_CURRENT_SOURCE_DIR}/local_bundle_adjuster.cc # remove in stella 0.3.11
               ${CMAKE_CURRENT_SOURCE_DIR}/pose_optimizer_factory.h
               ${CMAKE_CURRENT_SOURCE_DIR}/pose_optimizer_g2o.h
               ${CMAKE_CURRENT_SOURCE_DIR}/pose_optimizer_g2o.cc
               "$<$<BOOL:${USE_GTSAM}>:${CMAKE_CURRENT_SOURCE_DIR}/pose_optimizer_gtsam.h>"
               "$<$<BOOL:${USE_GTSAM}>:${CMAKE_CURRENT_SOURCE_DIR}/pose_optimizer_gtsam.cc>"
               ${CMAKE_CURRENT_SOURCE_DIR}/pose_optimizer.h
               #        ${CMAKE_CURRENT_SOURCE_DIR}/pose_optimizer.cc # remove in stella 0.3.11
               ${CMAKE_CURRENT_SOURCE_DIR}/terminate_action.h
               ${CMAKE_CURRENT_SOURCE_DIR}/terminate_action.cc
               ${CMAKE_CURRENT_SOURCE_DIR}/transform_optimizer.h
               ${CMAKE_CURRENT_SOURCE_DIR}/transform_optimizer.cc
               ####################################
               # plp-slam
               ${CMAKE_CURRENT_SOURCE_DIR}/local_bundle_adjuster_extended_line.h
               ${CMAKE_CURRENT_SOURCE_DIR}/local_bundle_adjuster_extended_line.cc
               ${CMAKE_CURRENT_SOURCE_DIR}/local_bundle_adjuster_extended_plane.h
               ${CMAKE_CURRENT_SOURCE_DIR}/local_bundle_adjuster_extended_plane.cc
               ${CMAKE_CURRENT_SOURCE_DIR}/pose_optimizer_extended_line.h
               ${CMAKE_CURRENT_SOURCE_DIR}/pose_optimizer_extended_line.cc)

# Install headers
file(GLOB HEADERS "${CMAKE_CURRENT_SOURCE_DIR}/*.h")
install(FILES ${HEADERS}
        DESTINATION ${STELLA_VSLAM_INCLUDE_INSTALL_DIR}/optimize)

# Append subdirectory
add_subdirectory(internal) # rename from add_subdirectory(g2o)
add_subdirectory(internal_gtsam)
