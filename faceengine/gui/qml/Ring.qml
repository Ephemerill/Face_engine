import QtQuick
import QtQuick.Shapes
import "."

// Animated circular progress ring (vector).
Shape {
    id: r
    property real value: 0
    property color color: Theme.accent
    property color track: Theme.separator
    property real lineWidth: 3
    property real shown: value
    Behavior on shown { NumberAnimation { duration: 700; easing.type: Easing.OutCubic } }
    preferredRendererType: Shape.CurveRenderer

    ShapePath {
        strokeColor: r.track
        strokeWidth: r.lineWidth
        fillColor: "transparent"
        PathAngleArc {
            centerX: r.width / 2; centerY: r.height / 2
            radiusX: r.width / 2 - r.lineWidth / 2; radiusY: r.height / 2 - r.lineWidth / 2
            startAngle: 0; sweepAngle: 360
        }
    }
    ShapePath {
        strokeColor: r.color
        strokeWidth: r.lineWidth
        fillColor: "transparent"
        capStyle: ShapePath.RoundCap
        PathAngleArc {
            centerX: r.width / 2; centerY: r.height / 2
            radiusX: r.width / 2 - r.lineWidth / 2; radiusY: r.height / 2 - r.lineWidth / 2
            startAngle: -90; sweepAngle: Math.max(0.01, 360 * Math.min(1, r.shown))
        }
    }
}
