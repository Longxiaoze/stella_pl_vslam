#include "stella_vslam/optimize/internal/line3d.h"
#include <g2o/stuff/misc.h>

namespace stella_vslam
{
    namespace optimize
    {
        namespace internal
        {

            using namespace std;

            static inline g2o::Matrix3 _skew(const g2o::Vector3 &t)
            {
                ::g2o::Matrix3 S;
                S << 0, -t.z(), t.y(), t.z(), 0, -t.x(), -t.y(), t.x(), 0;
                return S;
            }

            Vector6 Line3D::toCartesian() const
            {
                Vector6 cartesian;
                cartesian.tail<3>() = d() / d().norm();
                g2o::Matrix3 W = -_skew(d());
                number_t damping = g2o::cst(1e-9);
                g2o::Matrix3 A = W.transpose() * W + (g2o::Matrix3::Identity() * damping);
                cartesian.head<3>() = A.ldlt().solve(W.transpose() * w());
                return cartesian;
            }

            Line3D operator*(const g2o::Isometry3 &t, const Line3D &line)
            {
                Matrix6 A = Matrix6::Zero();
                A.block<3, 3>(0, 0) = t.linear();
                A.block<3, 3>(0, 3) = _skew(t.translation()) * t.linear();
                A.block<3, 3>(3, 3) = t.linear();
                Vector6 v = (Vector6)line;
                return Line3D(A * v);
            }

            Vector6 transformCartesianLine(const g2o::Isometry3 &t, const Vector6 &line)
            {
                Vector6 l;
                l.head<3>() = t * line.head<3>();
                l.tail<3>() = t.linear() * line.tail<3>();
                return normalizeCartesianLine(l);
            }

            Vector6 normalizeCartesianLine(const Vector6 &line)
            {
                g2o::Vector3 p0 = line.head<3>();
                g2o::Vector3 d0 = line.tail<3>();
                d0.normalize();
                p0 -= d0 * (d0.dot(p0));
                Vector6 nl;
                nl.head<3>() = p0;
                nl.tail<3>() = d0;
                return nl;
            }
        }
    }
}