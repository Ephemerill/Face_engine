import QtQuick
import "."

Rectangle {
    id: b
    property string text: ""
    property string icon: ""
    property string kind: "secondary"   // primary | secondary | destructive | plain | ghost
    property bool small: false
    signal clicked()

    implicitHeight: small ? 24 : 28
    implicitWidth: Math.max(implicitHeight, row.implicitWidth + (text ? (small ? 18 : 24) : 10))
    radius: small ? 6 : 7
    color: {
        if (kind === "primary") return ma.pressed ? Qt.darker(Theme.accent, 1.18) : (ma.containsMouse ? Qt.lighter(Theme.accent, 1.07) : Theme.accent)
        if (kind === "plain" || kind === "ghost") return ma.pressed ? Theme.pressed : (ma.containsMouse ? Theme.hover : "transparent")
        return ma.pressed ? Qt.darker(Theme.buttonBg, Theme.dark ? 0.85 : 1.06) : Theme.buttonBg
    }
    border.width: (kind === "secondary" || kind === "destructive") ? 0.5 : 0
    border.color: Theme.buttonBorder
    scale: ma.pressed ? 0.97 : 1
    Behavior on color { ColorAnimation { duration: 90 } }
    Behavior on scale { NumberAnimation { duration: 90; easing.type: Easing.OutQuad } }

    Row {
        id: row
        anchors.centerIn: parent
        spacing: 5
        Icon {
            visible: b.icon !== ""
            name: b.icon
            size: b.small ? 13 : 15
            stroke: 1.8
            color: label.color
            anchors.verticalCenter: parent.verticalCenter
        }
        Text {
            id: label
            visible: b.text !== ""
            text: b.text
            anchors.verticalCenter: parent.verticalCenter
            font.family: Theme.font
            font.pixelSize: b.small ? 12 : 13
            font.weight: Font.Medium
            color: b.kind === "primary" ? "white" : b.kind === "destructive" ? Theme.red
                 : b.kind === "ghost" ? Theme.secondary : Theme.text
        }
    }
    MouseArea {
        id: ma
        anchors.fill: parent
        hoverEnabled: true
        cursorShape: Qt.PointingHandCursor
        onClicked: b.clicked()
    }
}
