import QtQuick
import QtQuick.Effects
import "."

Item {
    id: s
    property bool checked: false
    signal toggled(bool value)
    implicitWidth: 38
    implicitHeight: 22

    Rectangle {
        anchors.fill: parent
        radius: height / 2
        color: s.checked ? Theme.accent : Theme.switchOff
        Behavior on color { ColorAnimation { duration: 160 } }
    }
    RectangularShadow {
        anchors.fill: knob
        radius: knob.radius
        blur: 4
        offset.y: 1
        color: "#40000000"
    }
    Rectangle {
        id: knob
        width: 18; height: 18; radius: 9
        y: 2
        x: s.checked ? s.width - width - 2 : 2
        color: "white"
        Behavior on x { NumberAnimation { duration: 180; easing.type: Easing.OutCubic } }
    }
    MouseArea {
        anchors.fill: parent
        cursorShape: Qt.PointingHandCursor
        onClicked: s.toggled(!s.checked)
    }
}
