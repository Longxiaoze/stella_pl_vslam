

#ifndef STELLA_VSLAM_OPTIMIZE_G2O_LANDMARK_VERTEX_CONTAINER_LINE3D_H
#define STELLA_VSLAM_OPTIMIZE_G2O_LANDMARK_VERTEX_CONTAINER_LINE3D_H

#include "stella_vslam/type.h"
#include "stella_vslam/data/landmark_line.h"
#include "stella_vslam/optimize/internal/line3d.h"
#include "stella_vslam/optimize/internal/landmark_vertex_line3d.h"

#include <unordered_map>

namespace stella_vslam
{

    namespace data
    {
        class Line;
    }

    namespace optimize
    {
        namespace internal
        {

            class landmark_vertex_container_line3d
            {
            public:
                /**
                 * Constructor
                 * @param offset
                 * @param num_reserve
                 */
                explicit landmark_vertex_container_line3d(const unsigned int offset, const unsigned int num_reserve = 200);

                /**
                 * Destructor
                 */
                virtual ~landmark_vertex_container_line3d() = default;

                /**
                 * Create and return the g2o vertex created from the specified landmark
                 * @param lm
                 * @param is_constant
                 * @return
                 */
                VertexLine3D *create_vertex(data::Line *lm, const bool is_constant)
                {
                    return create_vertex(lm->_id, lm->get_PlueckerCoord(), is_constant);
                }

                /**
                 * Create and return the g2o vertex created from the specified landmark
                 * @param id
                 * @param pos_w
                 * @param is_constant
                 * @return
                 */
                VertexLine3D *create_vertex(const unsigned int id, const Vec6_t &pos_w, const bool is_constant);

                /**
                 * Get vertex corresponding with the specified landmark
                 * @param lm
                 * @return
                 */
                inline VertexLine3D *get_vertex(data::Line *lm) const
                {
                    return get_vertex(lm->_id);
                }

                /**
                 * Get vertex corresponding with the specified landmark ID
                 * @param id
                 * @return
                 */
                inline VertexLine3D *get_vertex(const unsigned int id) const
                {
                    return vtx_container_.at(id);
                }

                /**
                 * Convert landmark to vertex ID
                 * @param lm
                 * @return
                 */
                inline unsigned int get_vertex_id(data::Line *lm) const
                {
                    return get_vertex_id(lm->_id);
                }

                /**
                 * Convert landmark ID to vertex ID
                 * @param id
                 * @return
                 */
                inline unsigned int get_vertex_id(const unsigned int id) const
                {
                    return offset_ + id;
                }

                /**
                 * Convert vertex to landmark ID
                 * @param vtx
                 * @return
                 */
                inline unsigned int get_id(VertexLine3D *vtx) const
                {
                    return vtx->id() - offset_;
                }

                /**
                 * Convert vertex ID to landmark ID
                 * @param vtx_id
                 * @return
                 */
                inline unsigned int get_id(const unsigned int vtx_id) const
                {
                    return vtx_id - offset_;
                }

                /**
                 * Contains the specified landmark or not
                 */
                inline bool contain(data::Line *lm) const
                {
                    return 0 != vtx_container_.count(lm->_id);
                }

                /**
                 * Get maximum vertex ID
                 * @return
                 */
                unsigned int get_max_vertex_id() const
                {
                    return max_vtx_id_;
                }

                typedef std::unordered_map<unsigned int, VertexLine3D *>::iterator iterator;
                typedef std::unordered_map<unsigned int, VertexLine3D *>::const_iterator const_iterator;

                iterator begin()
                {
                    return vtx_container_.begin();
                }

                const_iterator begin() const
                {
                    return vtx_container_.begin();
                }

                iterator end()
                {
                    return vtx_container_.end();
                }

                const_iterator end() const
                {
                    return vtx_container_.end();
                }

            private:
                //! vertex ID = offset + landmark ID
                const unsigned int offset_ = 0;

                //! key: landmark ID, value: vertex
                std::unordered_map<unsigned int, VertexLine3D *> vtx_container_;

                //! max vertex ID
                unsigned int max_vtx_id_ = 0;
            };

        } // namespace internal
    }     // namespace optimize
} // namespace stella_vslam

#endif // STELLA_VSLAM_OPTIMIZE_G2O_LANDMARK_VERTEX_CONTAINER_H
