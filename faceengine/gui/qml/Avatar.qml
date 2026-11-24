import QtQuick
import QtQuick.Effects
import "."

// Circular face avatar from the gallery (image://faces/t/<id>), initials fallback, optional strength ring.
Item {
    id: root
    property int tid: 0
    property string name: ""
    property color tint: Theme.accent
    property real size: 40
    property real ring: -1          // 0..1 shows a progress ring, -1 hides it
    property color ringColor: tint
    width: size
    height: size

    readonly property real inset: ring >= 0 ? Math.max(3, size * 0.075) : 0
    readonly property string initials: {
        var p = name.trim().split(/\s+/)
        return p.length > 1 ? (p[0][0] + p[p.length - 1][0]).toUpperCase() : (p[0] ? p[0].substring(0, 2).toUpperCase() : "?")
    }

    Rectangle {
        anchors.fill: parent
        anchors.margins: root.inset
        radius: width / 2
        color: Qt.rgba(root.tint.r, root.tint.g, root.tint.b, Theme.dark ? 0.28 : 0.18)
        Text {
            anchors.centerIn: parent
            text: root.initials
            color: root.tint
            font.family: Theme.font
            font.pixelSize: parent.width * 0.36
            font.weight: Font.DemiBold
            visible: img.status !== Image.Ready
        }
    }
    Image {
        id: img
        anchors.fill: parent
        anchors.margins: root.inset
        source: root.tid > 0 ? "image://faces/t/" + root.tid : ""
        sourceSize: Qt.size(112, 112)
        asynchronous: true
        smooth: true
        mipmap: true
        visible: false
    }
    Item {
        id: mask
        anchors.fill: img
        layer.enabled: true
        layer.smooth: true
        visible: false
        Rectangle { anchors.fill: parent; radius: width / 2; antialiasing: true }
    }
    MultiEffect {
        anchors.fill: img
        source: img
        maskEnabled: true
        maskSource: mask
        maskThresholdMin: 0.5
        maskSpreadAtMin: 1.0
        visible: img.status === Image.Ready
        opacity: visible ? 1 : 0
        Behavior on opacity { NumberAnimation { duration: Theme.normal } }
    }
    Ring {
        anchors.fill: parent
        visible: root.ring >= 0
        value: Math.max(0, root.ring)
        color: root.ringColor
        lineWidth: Math.max(2, root.size * 0.04)
    }
}
