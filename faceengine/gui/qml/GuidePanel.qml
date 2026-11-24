import QtQuick
import QtQuick.Effects
import "."

// Guided profile setup: shows which head angles are still needed, a live dot for where the head is
// pointing right now, the instruction, and what to fix when a capture is rejected.
Item {
    id: gp
    readonly property var g: backend.guide
    readonly property bool active: g.active === true
    width: 590
    height: 184
    opacity: active ? 1 : 0
    visible: opacity > 0.01
    scale: active ? 1 : 0.94
    Behavior on opacity { NumberAnimation { duration: Theme.normal } }
    Behavior on scale { NumberAnimation { duration: 280; easing.type: Easing.OutBack } }

    readonly property real cellSize: 40
    readonly property real gap: 6
    readonly property real gridSize: cellSize * 3 + gap * 2

    RectangularShadow { anchors.fill: card; radius: card.radius; blur: 40; offset.y: 14; color: "#90000000" }
    Rectangle {
        id: card
        anchors.fill: parent
        radius: 22
        color: Qt.rgba(0.09, 0.09, 0.10, 0.88)
        border.width: 0.5
        border.color: Qt.rgba(1, 1, 1, 0.20)
    }

    // ---------------- angle grid with live head dot
    Item {
        id: grid
        x: 26
        anchors.verticalCenter: parent.verticalCenter
        width: gp.gridSize
        height: gp.gridSize

        Repeater {
            model: 9
            delegate: Rectangle {
                readonly property int have: gp.g.have ? gp.g.have[index] : 0
                readonly property int need: gp.g.need ? gp.g.need[index] : 1
                readonly property bool done: have >= need
                readonly property bool target: gp.g.target === index
                x: (index % 3) * (gp.cellSize + gp.gap)
                y: Math.floor(index / 3) * (gp.cellSize + gp.gap)
                width: gp.cellSize
                height: gp.cellSize
                radius: 11
                color: done ? Theme.green : Qt.rgba(1, 1, 1, target ? 0.16 : 0.08)
                border.width: target ? 2 : 0
                border.color: Theme.accent
                Behavior on color { ColorAnimation { duration: Theme.slow } }

                Rectangle {   // partial fill: captures so far in this angle
                    visible: !parent.done && parent.have > 0
                    anchors.bottom: parent.bottom
                    anchors.horizontalCenter: parent.horizontalCenter
                    anchors.bottomMargin: 5
                    width: (parent.width - 14) * parent.have / parent.need
                    height: 3
                    radius: 1.5
                    color: Theme.green
                }
                Icon {
                    anchors.centerIn: parent
                    name: "check"
                    size: 20
                    stroke: 2.4
                    color: "white"
                    scale: parent.done ? 1 : 0
                    Behavior on scale { NumberAnimation { duration: 320; easing.type: Easing.OutBack } }
                }
                Rectangle {   // pulse on the requested angle
                    anchors.fill: parent
                    radius: parent.radius
                    color: "transparent"
                    border.width: 2
                    border.color: Theme.accent
                    visible: parent.target
                    SequentialAnimation on opacity {
                        loops: Animation.Infinite; running: parent.target === true && gp.active === true
                        NumberAnimation { from: 1; to: 0.25; duration: 700; easing.type: Easing.InOutSine }
                        NumberAnimation { from: 0.25; to: 1; duration: 700; easing.type: Easing.InOutSine }
                    }
                }
            }
        }
        // live head-pose dot
        Rectangle {
            id: dot
            readonly property real nx: Math.max(-1, Math.min(1, (gp.g.yaw || 0) / 0.26))
            readonly property real ny: Math.max(-1, Math.min(1, (gp.g.pitch || 0) / 0.20))
            width: 14; height: 14; radius: 7
            x: grid.width / 2 + nx * (gp.cellSize + gp.gap) - width / 2
            y: grid.height / 2 + ny * (gp.cellSize + gp.gap) - height / 2
            color: "white"
            border.width: 2
            border.color: gp.g.cell === gp.g.target && gp.g.target >= 0 ? Theme.green : Theme.accent
            opacity: gp.g.visible ? 1 : 0
            Behavior on x { NumberAnimation { duration: 110; easing.type: Easing.OutCubic } }
            Behavior on y { NumberAnimation { duration: 110; easing.type: Easing.OutCubic } }
            Behavior on opacity { NumberAnimation { duration: Theme.normal } }
            Behavior on border.color { ColorAnimation { duration: 150 } }
        }
    }

    // ---------------- text + actions
    Column {
        anchors.left: grid.right
        anchors.leftMargin: 26
        anchors.right: parent.right
        anchors.rightMargin: 24
        anchors.verticalCenter: parent.verticalCenter
        spacing: 7

        Text {
            width: parent.width
            elide: Text.ElideRight
            text: "Completing " + (gp.g.name || "") + "’s profile"
            color: Qt.rgba(1, 1, 1, 0.6)
            font.family: Theme.font; font.pixelSize: 12; font.weight: Font.Medium
        }
        Text {
            width: parent.width
            wrapMode: Text.WordWrap
            text: gp.g.instruction || ""
            color: gp.g.complete ? Theme.green : "white"
            font.family: Theme.font; font.pixelSize: 20; font.weight: Font.Bold
        }
        Text {
            width: parent.width
            height: 34
            wrapMode: Text.WordWrap
            text: gp.g.complete ? (gp.g.added || 0) + " new photos added"
                  : gp.g.hint ? gp.g.hint
                  : !gp.g.visible ? (gp.g.bound ? "" : "If you aren't recognised, click yourself in the video.")
                  : gp.g.cell === gp.g.target ? "Hold that pose…" : "Move until the dot reaches the highlighted square."
            color: gp.g.hint && !gp.g.complete ? Theme.orange : Qt.rgba(1, 1, 1, 0.7)
            font.family: Theme.font; font.pixelSize: 13
        }
        Rectangle {
            width: parent.width
            height: 4
            radius: 2
            color: Qt.rgba(1, 1, 1, 0.14)
            Rectangle {
                width: parent.width * (gp.g.progress || 0)
                height: parent.height
                radius: 2
                color: Theme.green
                Behavior on width { NumberAnimation { duration: Theme.slow; easing.type: Easing.OutCubic } }
            }
        }
        Row {
            spacing: 8
            topPadding: 2
            MacButton {
                text: gp.g.complete ? "Done" : "Stop"
                kind: gp.g.complete ? "primary" : "secondary"
                small: true
                onClicked: backend.cancelGuide()
            }
            Text {
                anchors.verticalCenter: parent.verticalCenter
                text: Math.round((gp.g.progress || 0) * 100) + "% complete"
                color: Qt.rgba(1, 1, 1, 0.55)
                font.family: Theme.font; font.pixelSize: 12
            }
        }
    }
}
